# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Check ``affine_transfer_cost`` against bytes over capacity worked out by hand.

Each expected time below is computed in the test from the bytes a schedule moves and the capacities
the model is given, not by calling the code under test. The GH200 case uses the capacities of RFC
#9026, so its direct and sharded estimates are the RFC's own model rows (502 and 367 ms).
"""

from dataclasses import replace

import pytest

from deepspeed.checkpoint.affine import contiguous_split_map, replicated_map
from deepspeed.checkpoint.affine_replica_policy import first_holder, least_time, local_first_least_loaded
from deepspeed.checkpoint.affine_relay import RelayPlans, plan_relay_transfers
from deepspeed.checkpoint.affine_transfer import (AffineTransferError, InvalidReplicaPolicyError, PlanBudget,
                                                  ReplicaPart, plan_transfer, plan_transfers)
from deepspeed.checkpoint.affine_transfer_cost import (TransferCostModel, TransferStage, cheapest, cheapest_plans,
                                                       estimate_seconds, node_route)
from deepspeed.checkpoint.affine_transfer_executor import StagingBudget, TransferEndpoints

GiB = 1 << 30


def _one_sender_two_receivers():
    # 16 float32 elements to each of two receivers on another node, 8 elements per message: two rounds.
    plan = plan_transfer(replicated_map((4, 4), 2), replicated_map((4, 4), 1))
    return TransferStage([plan], TransferEndpoints({0: 0}, {0: 1, 1: 2}), 4, StagingBudget(32))


def test_a_round_takes_its_busiest_resource():
    stage = _one_sender_two_receivers()
    route = node_route({0: 0, 1: 1, 2: 1})
    # Each round, the sender sends 2 x 32 bytes and each receiver receives 32 bytes.
    receive_bound = {'network_send': 100.0, 'network_receive': 40.0}
    model = TransferCostModel(route, receive_bound, seconds_per_call=2.0, seconds_per_round=0.5)
    assert estimate_seconds([stage], model) == pytest.approx(2.0 + 2 * (0.5 + 32 / 40))
    send_bound = {'network_send': 50.0, 'network_receive': 1000.0}
    model = TransferCostModel(route, send_bound, seconds_per_call=2.0, seconds_per_round=0.5)
    assert estimate_seconds([stage], model) == pytest.approx(2.0 + 2 * (0.5 + 64 / 50))


def test_resources_bind_on_their_own():
    # Process 2 receives one row from process 0 on the other node and one from process 3 on its own,
    # in the same round. The two arrive over different resources, so the round takes the slower one,
    # not the sum: the mixed incast of RFC #9026 (45.8 ms predicted, 46.0 ms measured on GH200).
    plan = plan_transfer(replicated_map((2, 8), 1), contiguous_split_map((2, 8), [1, 1], 0))
    stage = TransferStage([plan], TransferEndpoints({0: 0, 1: 3}, {0: 2}), 4)
    route = node_route({0: 0, 2: 1, 3: 1}, intra_node=('device_pair', ))
    capacity = {'network_send': 1e9, 'network_receive': 16.0, 'device_pair': 32.0}
    assert estimate_seconds([stage], TransferCostModel(route, capacity)) == pytest.approx(max(32 / 16, 32 / 32))


def _rows_to_another_node(senders):
    # Process i sends its own row of 8 float32 (32 bytes) to process senders + i.
    rows = contiguous_split_map((senders, 8), [1] * senders, 0)
    endpoints = TransferEndpoints({i: i for i in range(senders)}, {i: senders + i for i in range(senders)})
    return TransferStage([plan_transfer(rows, rows)], endpoints, 4)


@pytest.mark.parametrize(
    'senders, card_of, card_send, card_receive, seconds',
    [
        (4, lambda process: 0, 40.0, 1e9, 4 * 32 / 40),  # all four rows leave through one card
        (4, lambda process: 0, 1e9, 20.0, 4 * 32 / 20),  # and arrive through one
        (4, lambda process: process % 2, 40.0, 1e9, 2 * 32 / 40),  # two cards on each node
        (1, lambda process: 0, 40.0, 1e9, 32 / 32),  # one GPU does not fill the card
    ])
def test_gpus_that_share_a_network_card_share_its_capacity(senders, card_of, card_send, card_receive, seconds):
    stage = _rows_to_another_node(senders)
    nodes = {process: process // senders for process in range(2 * senders)}
    capacity = {'network_send': 32.0, 'network_receive': 1e9, 'card_send': card_send, 'card_receive': card_receive}
    cards = {process: card_of(process) for process in nodes}
    shared = TransferCostModel(node_route(nodes, network_cards=cards), capacity)
    assert estimate_seconds([stage], shared) == pytest.approx(seconds)
    # Without cards, each GPU has the network to itself.
    assert estimate_seconds([stage], TransferCostModel(node_route(nodes), capacity)) == pytest.approx(32 / 32)


@pytest.mark.parametrize('nodes, cards', [([0, 1, 2, 2], [0, 0, 0, 1]), ([0, 0, 1, 2], [0, 1, 0, 0])])
def test_cards_with_the_same_number_on_two_nodes_are_two_cards(nodes, cards):
    # Processes 0 and 1 send to 2 and 3. One of the two sides has a node for each process, whose cards are both number
    # 0, and the other side has a single node with two cards.
    stage = _rows_to_another_node(2)
    route = node_route(dict(enumerate(nodes)), network_cards=dict(enumerate(cards)))
    capacity = {'network_send': 1e9, 'network_receive': 1e9, 'card_send': 40.0, 'card_receive': 40.0}
    assert estimate_seconds([stage], TransferCostModel(route, capacity)) == pytest.approx(32 / 40)


def test_a_message_inside_a_node_uses_no_network_card():
    nodes = {0: 0, 1: 0}
    assert node_route(nodes, network_cards=nodes)(0, 1) == node_route(nodes)(0, 1)


def test_a_message_leaves_once_its_regions_are_packed():
    # Process 0 sends each of two strided column blocks to its own receiver, packing each into its
    # arena: two regions. The receivers take theirs in place, so they launch no copy.
    plan = plan_transfer(contiguous_split_map((2, 4), [2, 2], 1), replicated_map((2, 4), 1))
    stage = TransferStage([plan], TransferEndpoints({0: 0}, {0: 1, 1: 2}), 4)
    route = node_route({0: 0, 1: 1, 2: 1})
    capacity = {'network_send': 32.0, 'network_receive': 1e9}  # the sender's 32 bytes take 1 s
    for seconds_per_region in (0.1, 2.0):
        model = TransferCostModel(route, capacity, seconds_per_run=0.5, seconds_per_run_region=seconds_per_region)
        assert estimate_seconds([replace(stage, prepared=True)],
                                model) == pytest.approx(0.5 + 2 * seconds_per_region + 1)

    # With both target locations on process 0, the two blocks are local copies: two regions, no message.
    local = TransferStage([plan], TransferEndpoints({0: 0}, {0: 0, 1: 0}), 4)
    model = TransferCostModel(route, capacity, seconds_per_call=0.5, seconds_per_region=0.25)
    assert estimate_seconds([local], model) == pytest.approx(0.5 + 2 * 0.25)


def _four_packed_rounds(**fields):
    # Two column halves of a 4 x 4 float32 parameter go from process 0 to process 1, 16 bytes per message: four
    # rounds, each packing one strided region. Process 1 receives every one of them in place.
    plan = plan_transfer(contiguous_split_map((4, 4), [2, 2], 1), replicated_map((4, 4), 1))
    return TransferStage([plan],
                         TransferEndpoints({0: 0}, {
                             0: 1,
                             1: 1
                         }),
                         4,
                         StagingBudget(16),
                         prepared=True,
                         **fields)


def test_launches_overlap_the_bytes_of_earlier_rounds():
    # Each message takes 1 s. While one is under way the host launches the next round's copy, so the slower of the
    # two sets the pace, and only the first copy and the last message are left uncovered.
    for seconds_per_region in (0.25, 2.0):
        model = TransferCostModel(TWO_PAIRED, {'device_pair': 16.0},
                                  seconds_per_run=0.0,
                                  seconds_per_run_region=seconds_per_region)
        expected = max(seconds_per_region + 4 * 1.0, 4 * seconds_per_region + 1.0)
        assert estimate_seconds([_four_packed_rounds()], model) == pytest.approx(expected)


def test_the_device_copies_regions_before_and_after_a_message():
    # One strided region on each side: 32 bytes packed on process 0, sent, and unpacked on process 1. The device
    # needs 32 / 64 s for the bytes and 0.25 s for the region itself, twice, around a message of 1 s.
    columns = contiguous_split_map((4, 4), [2, 2], 1)
    plan = plan_transfer(replicated_map((4, 4), 1), columns)
    stage = TransferStage([plan], TransferEndpoints({0: 0, 1: 1}, {0: 1}), 4, prepared=True)
    model = TransferCostModel(TWO_PAIRED, {'device_pair': 32.0},
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              device_seconds_per_region=0.25,
                              copy_capacity=64.0)
    # Process 0's half is contiguous there and strided in the target, so it is sent in place and unpacked. Process 1
    # then copies its own half: 32 more bytes in one more region.
    assert estimate_seconds([stage], model) == pytest.approx(1.0 + 2 * (32 / 64 + 0.25))
    # The device copies a region while the host launches it, so a launch shorter than the 0.75 s copy is hidden and a
    # longer one, here even longer than the message, takes its place.
    assert estimate_seconds([stage], replace(model, seconds_per_run_region=0.5)) == pytest.approx(1.0 + 2 * 0.75)
    assert estimate_seconds([stage], replace(model, seconds_per_run_region=2.0)) == pytest.approx(2 * 2.0)
    # One launch copies a fused list, and the device pays for its bytes alone.
    fused = replace(model, seconds_per_launch=0.0)
    assert estimate_seconds([replace(stage, fused=True)], fused) == pytest.approx(1.0 + 2 * 32 / 64)
    # The packing side pays the same way, once per round.
    assert estimate_seconds([_four_packed_rounds()], model) == pytest.approx(4 * (16 / 64 + 0.25 + 16 / 32))


def test_the_host_posts_every_message_of_a_round():
    # Process 0 posts two messages a round and each receiver one, over links too fast to matter. The rounds then
    # take the busiest host's posting time: 0.5 s for the call and 0.25 s per message.
    stage = replace(_one_sender_two_receivers(), prepared=True)
    model = TransferCostModel(node_route({
        0: 0,
        1: 1,
        2: 1
    }), {
        'network_send': 1e18,
        'network_receive': 1e18
    },
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              seconds_per_post=0.5,
                              seconds_per_message=0.25)
    assert estimate_seconds([stage], model) == pytest.approx(2 * (0.5 + 2 * 0.25))
    # A process posts its receives too: process 2 takes one message from each of two senders.
    plan = plan_transfer(replicated_map((4, 4), 1), contiguous_split_map((4, 4), [2, 2], 0))
    gathered = TransferStage([plan], TransferEndpoints({0: 0, 1: 1}, {0: 2}), 4, prepared=True)
    three_hosts = replace(model, route=node_route({0: 0, 1: 1, 2: 2}))
    assert estimate_seconds([gathered], three_hosts) == pytest.approx(0.5 + 2 * 0.25)
    # Over a slow link the posting of round 2 is hidden behind the bytes of round 1.
    slow = replace(model, capacity={'network_send': 16.0, 'network_receive': 1e18})
    assert estimate_seconds([stage], slow) == pytest.approx(0.5 + 2 * 0.25 + 2 * 64 / 16)


def test_a_receiver_waits_for_the_sender_to_pack():
    # Two 64-byte parameters share one message, so process 0 packs both and process 1 unpacks both. At 64 B/s each
    # side copies for 2 s, one after the other, around a message of 128 / 32 s.
    plan = plan_transfer(replicated_map((4, 4), 1), replicated_map((4, 4), 1))
    stage = TransferStage([plan, plan], TransferEndpoints({0: 0}, {0: 1}), 4, prepared=True)
    model = TransferCostModel(TWO_PAIRED, {'device_pair': 32.0},
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              copy_capacity=64.0)
    assert estimate_seconds([stage], model) == pytest.approx(2.0 + 4.0 + 2.0)


@pytest.mark.parametrize('rounds, waits', [(1, 1), (32, 1), (33, 2), (64, 2)])
def test_the_host_waits_for_its_messages_every_32_rounds_and_at_the_end(rounds, waits):
    # One contiguous row of ``rounds`` float32 elements, one element per message.
    plan = plan_transfer(replicated_map((1, rounds), 1), replicated_map((1, rounds), 1))
    stage = TransferStage([plan], TransferEndpoints({0: 0}, {0: 1}), 4, StagingBudget(4), prepared=True)
    model = TransferCostModel(TWO_PAIRED, {'device_pair': 4.0},
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              seconds_per_wait=0.5)
    assert estimate_seconds([stage], model) == pytest.approx(rounds * 1.0 + waits * 0.5)


def test_a_one_shot_call_builds_a_view_for_every_region_it_sends():
    # Both rounds are sent and received in place, so nothing is copied, but a one-shot call still builds the view
    # it sends: two on process 0 in each round. A prepared run built them before.
    stage = _one_sender_two_receivers()
    model = TransferCostModel(node_route({
        0: 0,
        1: 1,
        2: 1
    }), {
        'network_send': 1e18,
        'network_receive': 1e18
    },
                              seconds_per_region=0.5,
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.5)
    assert estimate_seconds([stage], model) == pytest.approx(2 * 2 * 0.5)
    assert estimate_seconds([replace(stage, prepared=True)], model) == pytest.approx(0.0, abs=1e-12)


def test_a_one_shot_call_works_through_each_distinct_plan_once():
    # A plan of two segments. Two requests that share it cost one pass over them, and two equal plans built
    # separately cost two. A prepared run did this work before.
    def halves():
        return plan_transfer(replicated_map((4, 4), 1), contiguous_split_map((4, 4), [2, 2], 0))

    shared, model = halves(), TransferCostModel(TWO_PAIRED, {'device_pair': 1e18},
                                                seconds_per_segment=0.5,
                                                seconds_per_run=0.0,
                                                seconds_per_run_region=0.0)
    stage = TransferStage([shared, shared], TransferEndpoints({0: 0, 1: 1}, {0: 1}), 4)
    assert estimate_seconds([stage], model) == pytest.approx(2 * 0.5)
    assert estimate_seconds([replace(stage, plans=[halves(), halves()])], model) == pytest.approx(4 * 0.5)
    assert estimate_seconds([replace(stage, prepared=True)], model) == pytest.approx(0.0, abs=1e-12)


def test_gh200_relay_beats_direct_and_sharded():
    # 8 GiB of bf16 from trainers on node 0 into four engines on node 1, with the GH200 capacities of
    # RFC #9026: 68.4 GB/s network send and 23.4 GB/s network receive per GPU, 52.1 GB/s per NVLink pair.
    shape, element_size, budget = (4, GiB), 2, StagingBudget(64 << 20)
    trainers = {i: i for i in range(4)}
    engines = {i: 4 + i for i in range(4)}
    nodes = {process: process // 4 for process in range(8)}
    capacity = {'network_send': 68.4e9, 'network_receive': 23.4e9, 'device_pair': 52.1e9}
    model = TransferCostModel(node_route(nodes, intra_node=('device_pair', )), capacity)
    every_engine = replicated_map(shape, 4)
    rows = contiguous_split_map(shape, [1] * 4, 0)

    # Direct: every engine reads the whole weight from trainer 0, whose network send carries it four times.
    direct_plan = plan_transfer(every_engine, replicated_map(shape, 1))
    direct = [TransferStage([direct_plan], TransferEndpoints({0: 0}, engines), element_size, budget)]

    # Sharded: each trainer holds one row, so every engine receives the whole weight from four senders.
    sharded_plan = plan_transfer(every_engine, rows)
    sharded = [TransferStage([sharded_plan], TransferEndpoints(trainers, engines), element_size, budget)]

    # Relay: each engine fetches one row from its own trainer replica, then the engines exchange the
    # rows inside node 1. An engine's own row stays on its GPU in stage two, so it moves no bytes.
    fetch_plan = plan_transfers({'w': (rows, replicated_map(shape, 4))},
                                source_processes=trainers,
                                target_processes=engines,
                                element_size={'w': element_size},
                                replica_policy=local_first_least_loaded)['w']
    spread_plan = plan_transfer(every_engine, rows)
    relay = [
        TransferStage([fetch_plan], TransferEndpoints(trainers, engines), element_size, budget),
        TransferStage([spread_plan], TransferEndpoints(engines, engines), element_size, budget),
    ]

    choice = cheapest({'direct': direct, 'sharded': sharded, 'relay': relay}, model)
    weight = 8 * GiB
    assert choice.seconds['direct'] == pytest.approx(4 * weight / 68.4e9)
    assert choice.seconds['sharded'] == pytest.approx(weight / 23.4e9)
    assert choice.seconds['relay'] == pytest.approx(weight / 4 / 23.4e9 + weight / 4 / 52.1e9)
    assert choice.name == 'relay'


def test_a_tie_goes_to_the_first_name():
    stage = _one_sender_two_receivers()
    capacity = {'network_send': 1.0, 'network_receive': 1.0}
    choice = cheapest({'b': [stage], 'a': [stage]}, TransferCostModel(node_route({0: 0, 1: 1, 2: 1}), capacity))
    assert choice.name == 'a'
    assert choice.seconds['a'] == choice.seconds['b']


def test_inputs_it_cannot_price_are_refused():
    stage = _one_sender_two_receivers()
    both = {'network_send': 1.0, 'network_receive': 1.0}
    with pytest.raises(AffineTransferError, match='no capacity for'):
        estimate_seconds([stage], TransferCostModel(node_route({0: 0, 1: 1, 2: 1}), {'network_send': 1.0}))
    with pytest.raises(AffineTransferError, match='has no node'):
        estimate_seconds([stage], TransferCostModel(node_route({0: 0, 1: 1}), both))
    nodes = {0: 0, 1: 1, 2: 1}
    with pytest.raises(AffineTransferError, match='process 2 has no network card'):
        estimate_seconds([stage], TransferCostModel(node_route(nodes, network_cards={0: 0, 1: 0}), both))
    with pytest.raises(AffineTransferError, match="no capacity for 'card_send'"):
        estimate_seconds([stage], TransferCostModel(node_route(nodes, network_cards=nodes), both))
    with pytest.raises(AffineTransferError, match='positive finite'):
        TransferCostModel(node_route({}), {'network_send': 0.0})
    with pytest.raises(AffineTransferError, match='unknown intra-node resource'):
        node_route({}, intra_node=('nvlink', ))
    with pytest.raises(AffineTransferError, match='no candidate'):
        cheapest({}, TransferCostModel(node_route({}), {}))
    with pytest.raises(AffineTransferError, match='seconds_per_run is -1.0'):
        TransferCostModel(node_route({}), {}, seconds_per_run=-1.0)
    with pytest.raises(AffineTransferError, match='seconds_per_launch is inf'):
        TransferCostModel(node_route({}), {}, seconds_per_launch=float('inf'))
    with pytest.raises(AffineTransferError, match='seconds_per_buffer is None'):
        TransferCostModel(node_route({}), {}, seconds_per_buffer=None)
    with pytest.raises(AffineTransferError, match="window capacity of 'device_pair' is 0.0"):
        TransferCostModel(node_route({}), {}, window_capacity={'device_pair': 0.0})
    with pytest.raises(AffineTransferError, match="kernel window capacity of 'device_pair' is 0.0"):
        TransferCostModel(node_route({}), {}, kernel_window_capacity={'device_pair': 0.0})
    with pytest.raises(AffineTransferError, match='copy_capacity is 0.0'):
        TransferCostModel(node_route({}), {}, copy_capacity=0.0)
    with pytest.raises(AffineTransferError, match='seconds_per_wait is -1.0'):
        TransferCostModel(node_route({}), {}, seconds_per_wait=-1.0)
    with pytest.raises(AffineTransferError, match='seconds_per_last_peer_byte is -1.0'):
        TransferCostModel(node_route({}), {}, seconds_per_last_peer_byte=-1.0)


def _rows_on_three_holders():
    # 8 rows of 1,024 float32 (32 KiB) held on processes 0, 1 and 2, needed whole by process 3, where
    # each GPU pair has its own 100 GB/s link.
    pairs = {'w': (replicated_map((8, 1024), 1), replicated_map((8, 1024), 3))}
    route = node_route({process: 0 for process in range(4)}, intra_node=('device_pair', ))
    return pairs, TransferCostModel(route, {'device_pair': 100e9})


def test_cheapest_plans_returns_the_cheapest_candidates_own_plans():
    pairs, model = _rows_on_three_holders()
    policies = {'first': first_holder, 'least_time': least_time(model, min_split_bytes=4096)}
    kwargs = dict(source_processes={0: 0, 1: 1, 2: 2}, target_processes={0: 3}, min_split_bytes=4096)
    plans, choice = cheapest_plans(pairs, model, policies, element_size=4, **kwargs)
    # One read takes all 32 KiB over one link; the split's largest part, 3 rows, takes 12 KiB over its own.
    assert choice.seconds == {'first': pytest.approx(32768 / 100e9), 'least_time': pytest.approx(12288 / 100e9)}
    assert choice.name == 'least_time'
    assert plans == plan_transfers(pairs, element_size={'w': 4}, replica_policy=policies['least_time'], **kwargs)


def _two_messages_to_one_peer():
    # 5 and 3 float32 from process 0 to process 1, 4 elements per message. In the order a, b the
    # chunks pack as [a 4], [a 1 + b 3]: two rounds. In the order b, a: [b 3], [a 4], [a 1]: three.
    pairs = {
        'a': (replicated_map((5, ), 1), replicated_map((5, ), 1)),
        'b': (replicated_map((3, ), 1), replicated_map((3, ), 1))
    }
    model = TransferCostModel(node_route({
        0: 0,
        1: 0
    }), {
        'device_send': 16.0,
        'device_receive': 16.0
    },
                              seconds_per_round=1.0)
    return pairs, model


def test_cheapest_plans_prices_the_order_the_executor_runs():
    pairs, model = _two_messages_to_one_peer()
    kwargs = dict(source_processes={0: 0}, target_processes={0: 1}, element_size=4, budget=StagingBudget(16))
    _, in_order = cheapest_plans(pairs, model, {'local': local_first_least_loaded}, **kwargs)
    _, reversed_order = cheapest_plans(pairs, model, {'local': local_first_least_loaded}, order=['b', 'a'], **kwargs)
    # 16 + 16 bytes at 16 B/s over two rounds of 1 s; 12 + 16 + 4 bytes over three.
    assert in_order.seconds == {'local': pytest.approx(2 * 1.0 + 32 / 16)}
    assert reversed_order.seconds == {'local': pytest.approx(3 * 1.0 + 32 / 16)}


@pytest.mark.parametrize('order', [['a'], ['a', 'b', 'c'], ['a', 'b', 'b'], ['a', 'a']])
def test_cheapest_plans_refuses_an_order_that_is_not_a_permutation(order):
    pairs, model = _two_messages_to_one_peer()
    with pytest.raises(AffineTransferError):
        cheapest_plans(pairs,
                       model, {'local': local_first_least_loaded},
                       source_processes={0: 0},
                       target_processes={0: 1},
                       element_size=4,
                       order=order)


@pytest.mark.parametrize('element_size', [{'w': 4}, 0, -4, True, 4.0])
def test_cheapest_plans_needs_one_element_size(element_size):
    pairs, model = _rows_on_three_holders()
    with pytest.raises(AffineTransferError):
        cheapest_plans(pairs,
                       model, {'first': first_holder},
                       source_processes={
                           0: 0,
                           1: 1,
                           2: 2
                       },
                       target_processes={0: 3},
                       element_size=element_size)


def test_cheapest_plans_needs_a_policy():
    pairs, model = _rows_on_three_holders()
    with pytest.raises(AffineTransferError):
        cheapest_plans(pairs, model, {}, source_processes={0: 0, 1: 1, 2: 2}, target_processes={0: 3}, element_size=4)


# A float32 parameter that is just large enough for a relay to cut it into bands: 4 rows of 64 KiB.
SHAPE, WEIGHT = (4, 1 << 14), 4 << 16
ENGINES = dict(source_processes={0: 0}, target_processes={0: 1, 1: 2}, element_size=4)


def _two_engines(network):
    # Process 0 trains on node 0, and processes 1 and 2 of node 1 both need the whole parameter.
    pairs = {'w': (replicated_map(SHAPE, 2), replicated_map(SHAPE, 1))}
    nodes = {0: 0, 1: 1, 2: 1}
    capacity = {'network_send': network, 'network_receive': 1e15, 'device_pair': 100e9}
    return pairs, nodes, TransferCostModel(node_route(nodes, ('device_pair', )), capacity)


def test_cheapest_plans_relays_when_the_network_is_slow():
    pairs, nodes, model = _two_engines(network=10e9)
    plans, choice = cheapest_plans(pairs, model, {'first': first_holder}, nodes=nodes, **ENGINES)
    # Directly, process 0 sends the parameter twice. With a relay it sends it once, half to each engine, and the
    # engines then exchange their halves, each over its own link.
    assert choice.seconds == {
        'first': pytest.approx(2 * WEIGHT / 10e9),
        'first+relay': pytest.approx(WEIGHT / 10e9 + WEIGHT / 2 / 100e9)
    }
    assert choice.name == 'first+relay'
    sizes = dict(ENGINES, element_size={'w': 4})
    relay = plan_relay_transfers(pairs, nodes, replica_policy=first_holder, **sizes)
    assert isinstance(plans, RelayPlans)
    assert (plans.first, plans.second) == (relay.first, relay.second)


def test_cheapest_plans_stays_direct_when_the_network_is_fast():
    pairs, nodes, model = _two_engines(network=1e15)
    plans, choice = cheapest_plans(pairs, model, {'first': first_holder}, nodes=nodes, **ENGINES)
    assert choice.name == 'first'
    assert set(choice.seconds) == {'first', 'first+relay'}
    sizes = dict(ENGINES, element_size={'w': 4})
    assert plans == plan_transfers(pairs, replica_policy=first_holder, **sizes)


def test_cheapest_plans_has_no_relay_where_no_node_needs_a_block_twice():
    pairs, _, _ = _two_engines(network=10e9)
    nodes = {0: 0, 1: 1, 2: 2}
    model = TransferCostModel(node_route(nodes), {'network_send': 10e9, 'network_receive': 10e9})
    _, choice = cheapest_plans(pairs, model, {'first': first_holder}, nodes=nodes, **ENGINES)
    assert set(choice.seconds) == {'first'}


def test_a_relay_reads_the_holders_its_policy_picks():
    # Trainers 0 and 1 both hold the parameter, and trainer 1 sends ten times as fast.
    pairs = {'w': (replicated_map(SHAPE, 2), replicated_map(SHAPE, 2))}
    nodes = {0: 0, 1: 0, 2: 1, 3: 1}

    def route(sender, receiver):
        return ((('slow', 'fast', 'device', 'device')[sender], sender), )

    def last_holder(requests):
        return [request.candidates[-1].source_rank for request in requests]

    model = TransferCostModel(route, {'slow': 1e9, 'fast': 10e9, 'device': 100e9})
    plans, choice = cheapest_plans(pairs,
                                   model, {
                                       'first': first_holder,
                                       'last': last_holder
                                   },
                                   nodes=nodes,
                                   source_processes={
                                       0: 0,
                                       1: 1
                                   },
                                   target_processes={
                                       0: 2,
                                       1: 3
                                   },
                                   element_size=4)
    second = WEIGHT / 2 / 100e9
    assert choice.seconds == {
        'first': pytest.approx(2 * WEIGHT / 1e9),
        'first+relay': pytest.approx(WEIGHT / 1e9 + second),
        'last': pytest.approx(2 * WEIGHT / 10e9),
        'last+relay': pytest.approx(WEIGHT / 10e9 + second)
    }
    assert choice.name == 'last+relay'
    assert {segment.source_rank for segment in plans.first['w'].segments} == {1}


def test_cheapest_plans_prices_how_the_calls_will_run():
    # Two trainers hold the left and the right half of every row, so an engine spreads two strided regions in either
    # plan. The second call of a relay moves whole rows, which arrive in place.
    pairs = {'w': (replicated_map(SHAPE, 2), contiguous_split_map(SHAPE, [SHAPE[1] // 2] * 2, 1))}
    nodes = {0: 0, 1: 0, 2: 1, 3: 1}
    fast = {'network_send': 1e18, 'network_receive': 1e18, 'device_send': 1e18, 'device_receive': 1e18}
    model = TransferCostModel(node_route(nodes),
                              fast,
                              seconds_per_call=100.0,
                              seconds_per_region=50.0,
                              seconds_per_run=0.25,
                              seconds_per_run_region=10.0,
                              seconds_per_launch=1.0)
    kwargs = dict(source_processes={0: 0, 1: 1}, target_processes={0: 2, 1: 3}, element_size=4, nodes=nodes)
    policies = {'first': first_holder}
    _, choice = cheapest_plans(pairs, model, policies, prepared=True, **kwargs)
    assert choice.seconds == {'first': pytest.approx(0.25 + 2 * 10), 'first+relay': pytest.approx(2 * 0.25 + 2 * 10)}
    _, choice = cheapest_plans(pairs, model, policies, prepared=True, fused=True, **kwargs)
    assert choice.seconds == {'first': pytest.approx(0.25 + 1), 'first+relay': pytest.approx(2 * 0.25 + 1)}


def test_a_relay_runs_within_the_budgets_it_is_given():
    pairs, nodes, model = _two_engines(network=1e18)
    fast = {'network_send': 1e18, 'network_receive': 1e18, 'device_pair': 1e18}
    model = replace(model, capacity=fast, seconds_per_round=1.0)
    kwargs = dict(ENGINES, nodes=nodes, budget=StagingBudget(WEIGHT // 4))
    # A message is at most a quarter of the parameter, and an engine gets all of it directly but half of it in each
    # call of a relay.
    _, choice = cheapest_plans(pairs, model, {'first': first_holder}, **kwargs)
    assert choice.seconds == {'first': pytest.approx(4.0), 'first+relay': pytest.approx(2.0 + 2.0)}

    # The second plan of the relay meets two targets with two relay shards, and the direct one two targets with one.
    limits = PlanBudget(max_pair_checks=3)
    cheapest_plans(pairs, model, {'first': first_holder}, limits=limits, **ENGINES)
    with pytest.raises(AffineTransferError, match='max_pair_checks 3'):
        cheapest_plans(pairs, model, {'first': first_holder}, limits=limits, nodes=nodes, **ENGINES)


def test_a_relay_keeps_the_smallest_part_of_a_split():
    # Half of the parameter is 128 KiB, but half of a relay shard is only 64 KiB.
    def halves(requests):
        answers = []
        for request in requests:
            (row, column), (rows, columns) = request.logical_origin, request.shape
            half = (rows // 2, columns)
            answers.append([ReplicaPart((row, column), half, 0), ReplicaPart((row + rows // 2, column), half, 0)])
        return answers

    pairs, nodes, model = _two_engines(network=10e9)
    cheapest_plans(pairs, model, {'halves': halves}, min_split_bytes=100 << 10, **ENGINES)
    with pytest.raises(InvalidReplicaPolicyError, match='65536 bytes, under min_split_bytes'):
        cheapest_plans(pairs, model, {'halves': halves}, min_split_bytes=100 << 10, nodes=nodes, **ENGINES)


def test_cheapest_plans_refuses_nodes_and_names_it_cannot_use():
    pairs, nodes, model = _two_engines(network=10e9)
    for process in nodes:
        rest = {other: node for other, node in nodes.items() if other != process}
        with pytest.raises(AffineTransferError, match=f'process {process} has no node'):
            cheapest_plans(pairs, model, {'first': first_holder}, nodes=rest, **ENGINES)
    policies = {'first': first_holder, 'first+relay': local_first_least_loaded}
    with pytest.raises(AffineTransferError, match="'first\\+relay'"):
        cheapest_plans(pairs, model, policies, nodes=nodes, **ENGINES)


# Three processes of one node, joined pairwise by NVLink.
PAIRS = node_route({0: 0, 1: 0, 2: 0}, ('device_pair', ))


def _two_column_halves():
    # Process 0 sends each column half (8 float32 elements, strided, so staged) to processes 1 and 2 in
    # round 0, and they receive in place: two staged regions on process 0, in one round.
    plan = plan_transfer(contiguous_split_map((4, 4), [2, 2], 1), replicated_map((4, 4), 1))
    return TransferStage([plan], TransferEndpoints({0: 0}, {0: 1, 1: 2}), 4, StagingBudget(1 << 20))


def test_a_prepared_run_pays_seconds_per_run_instead_of_seconds_per_call():
    stage = _two_column_halves()
    model = TransferCostModel(PAIRS, {'device_pair': 1e18},
                              seconds_per_call=1.0,
                              seconds_per_run=0.25,
                              seconds_per_run_region=0.0)
    one_shot = estimate_seconds([stage], model)
    prepared = estimate_seconds([replace(stage, prepared=True)], model)
    assert one_shot - prepared == pytest.approx(0.75)


def test_fused_copies_pay_one_launch_per_copy_list():
    stage = _two_column_halves()
    model = TransferCostModel(PAIRS, {'device_pair': 1e18},
                              seconds_per_run=0.0,
                              seconds_per_run_region=1.0,
                              seconds_per_launch=0.5)
    # Unfused, process 0 copies its two regions one by one; fused, both are round 0's one pack list.
    assert estimate_seconds([replace(stage, prepared=True)], model) == pytest.approx(2 * 1.0)
    assert estimate_seconds([replace(stage, prepared=True, fused=True)], model) == pytest.approx(1 * 0.5)


def test_fused_copies_without_a_prepared_run_are_refused():
    calibrated = TransferCostModel(PAIRS, {'device_pair': 1e9}, seconds_per_run=0.0, seconds_per_launch=0.0)
    with pytest.raises(AffineTransferError, match='fused copies need a prepared transfer'):
        estimate_seconds([replace(_two_column_halves(), fused=True)], calibrated)


@pytest.mark.parametrize('stage_fields, model_fields, missing', [
    ({
        'prepared': True
    }, {}, 'no seconds_per_run,'),
    ({
        'prepared': True
    }, {
        'seconds_per_run': 0.0
    }, 'no seconds_per_run_region,'),
    ({
        'prepared': True,
        'fused': True
    }, {
        'seconds_per_run': 0.0
    }, 'no seconds_per_launch,'),
])
def test_a_run_the_model_was_not_calibrated_for_is_refused(stage_fields, model_fields, missing):
    model = TransferCostModel(PAIRS, {'device_pair': 1e9}, **model_fields)
    with pytest.raises(AffineTransferError, match=missing):
        estimate_seconds([replace(_two_column_halves(), **stage_fields)], model)


def _row_halves_into_process_1():
    # Location 0 (process 0) sends its 8 elements to process 1; location 1 (process 1) copies its 8 locally.
    plan = plan_transfer(replicated_map((4, 4), 1), contiguous_split_map((4, 4), [2, 2], 0))
    return TransferStage([plan], TransferEndpoints({0: 0, 1: 1}, {0: 1}), 4, StagingBudget(1 << 20), prepared=True)


TWO_PAIRED = node_route({0: 0, 1: 0}, ('device_pair', ))


def _window_model(**fields):
    defaults = dict(seconds_per_run_region=0.1, seconds_per_run=0.25, seconds_per_window_barrier=0.5)
    return TransferCostModel(TWO_PAIRED, {'device_pair': 1e18}, **{**defaults, **fields})


def test_window_copies_leave_the_rounds_and_take_their_own_phase():
    # 8 elements x 4 bytes = 32 bytes through the window at 32 B/s = 1 s, and no message is left. Process 1 makes
    # its local copy (0.1 s) after the rounds, then the window phase: a 0.5 s barrier and the 1 s copy.
    windowed = replace(_row_halves_into_process_1(), window_locations=[({0}, set())])
    model = _window_model(window_capacity={'device_pair': 32.0})
    assert estimate_seconds([windowed], model) == pytest.approx(0.25 + 0.1 + 0.5 + 1.0)


def test_without_window_locations_the_same_stage_is_priced_as_messages():
    # One 32-byte message at 1e18 B/s and one local copy: max(rounds, launches) = 0.1 s, and no window phase.
    model = _window_model(window_capacity={'device_pair': 32.0})
    assert estimate_seconds([_row_halves_into_process_1()], model) == pytest.approx(0.25 + 0.1)


def test_window_copies_use_the_message_capacity_when_no_window_capacity_is_given():
    plain = TransferCostModel(TWO_PAIRED, {'device_pair': 32.0},
                              seconds_per_run_region=0.1,
                              seconds_per_run=0.25,
                              seconds_per_window_barrier=0.5)
    windowed = replace(_row_halves_into_process_1(), window_locations=[({0}, set())])
    assert estimate_seconds([windowed], plain) == pytest.approx(0.25 + 0.1 + 0.5 + 1.0)


def test_a_window_copy_over_a_resource_the_window_capacity_does_not_name_is_refused():
    windowed = replace(_row_halves_into_process_1(), window_locations=[({0}, set())])
    with pytest.raises(AffineTransferError, match="no window capacity for 'device_pair'"):
        estimate_seconds([windowed], _window_model(window_capacity={'network_send': 1.0}))


def test_a_window_location_on_the_target_process_is_priced_as_a_local_copy():
    model = _window_model(window_capacity={'device_pair': 32.0})
    stage = _row_halves_into_process_1()
    on_target = replace(stage, window_locations=[({1}, set())])
    assert estimate_seconds([on_target], model) == pytest.approx(estimate_seconds([stage], model))


def test_a_batch_of_window_copies_and_messages_copies_through_the_window_after_the_rounds():
    # The first plan's 8 elements go through the window; the second plan's are one 32-byte message. Process 1
    # copies both plans' local halves (2 x 0.1 s) in the rounds phase, then the window copy takes its own phase.
    stage = _row_halves_into_process_1()
    batch = replace(stage, plans=[stage.plans[0], stage.plans[0]], window_locations=[({0}, set()), (set(), set())])
    model = _window_model(window_capacity={'device_pair': 32.0})
    message = 32 / 1e18
    assert estimate_seconds([batch], model) == pytest.approx(0.25 + max(message, 2 * 0.1) + 0.5 + 32 / 32.0)


def test_one_process_makes_its_window_copies_one_after_another():
    # Process 0 pushes 32 bytes to each of processes 1 and 2, over separate 32 B/s links. It copies to one peer at
    # a time, so that takes 2 s, not the 1 s of two copies at once.
    pushed = replace(_two_column_halves(), prepared=True, window_locations=[(set(), {0, 1})])
    model = TransferCostModel(PAIRS, {'device_pair': 32.0}, seconds_per_run=0.0, seconds_per_run_region=0.0)
    assert estimate_seconds([pushed], model) == pytest.approx(2.0)


def _pushed_rows(copier, sizes, axis=0):
    """``copier`` pushes ``sizes`` rows (or columns) of a 4 x 4 float32 parameter to the other two of processes 0-2."""
    plan = plan_transfer(contiguous_split_map((4, 4), sizes, axis), replicated_map((4, 4), 1))
    peers = [process for process in range(3) if process != copier]
    endpoints = TransferEndpoints({0: copier}, dict(enumerate(peers)))
    return TransferStage([plan], endpoints, 4, prepared=True, window_locations=[(set(), {0, 1})])


def test_plain_copies_to_the_last_of_several_peers_can_cost_more_per_byte():
    model = TransferCostModel(PAIRS, {'device_pair': 32.0},
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              seconds_per_launch=0.0,
                              seconds_per_last_peer_byte=0.125)
    # All 64 bytes take 2 s at 32 B/s. Process 0 reaches process 2 last, with one row of 16 bytes.
    uneven = _pushed_rows(0, [3, 1])
    assert estimate_seconds([uneven], model) == pytest.approx(2.0 + 16 * 0.125)
    # Process 1 starts at process 2, so its last peer is process 0, with three rows.
    assert estimate_seconds([_pushed_rows(1, [3, 1])], model) == pytest.approx(2.0 + 48 * 0.125)
    # A kernel makes strided and fused copies, and a single peer has no peer before it.
    assert estimate_seconds([_pushed_rows(0, [2, 2], axis=1)], model) == pytest.approx(2.0)
    assert estimate_seconds([replace(uneven, fused=True)], model) == pytest.approx(2.0)
    one_peer = replace(uneven, endpoints=TransferEndpoints({0: 0}, {0: 1, 1: 1}))
    assert estimate_seconds([one_peer], model) == pytest.approx(2.0)
    # Reading from a peer and writing to it is still one peer: process 2 reads two rows and writes one, 48 bytes.
    swapped = contiguous_split_map((3, 4), [2, 1], 0)
    swap = replace(uneven,
                   plans=[plan_transfer(swapped, swapped)],
                   endpoints=TransferEndpoints({
                       0: 1,
                       1: 2
                   }, {
                       0: 2,
                       1: 1
                   }),
                   window_locations=[({0}, {1})])
    assert estimate_seconds([swap], model) == pytest.approx(48 / 32)


def test_the_device_pays_for_each_region_it_copies_through_a_window():
    # Process 0 pushes one region of 32 bytes to each of processes 1 and 2, one after another.
    pushed = replace(_two_column_halves(), prepared=True, window_locations=[(set(), {0, 1})])
    model = TransferCostModel(PAIRS, {'device_pair': 32.0},
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              device_seconds_per_region=0.25)
    assert estimate_seconds([pushed], model) == pytest.approx(2 * (32 / 32 + 0.25))
    # The host launches them meanwhile, and sets the time when that takes longer.
    assert estimate_seconds([pushed], replace(model, seconds_per_run_region=3.0)) == pytest.approx(2 * 3.0)


def test_window_copies_a_kernel_makes_can_have_a_capacity_of_their_own():
    # Process 0 pushes 32 bytes to each of processes 1 and 2: rows, which are contiguous, or column halves.
    rows, columns = _pushed_rows(0, [2, 2]), _pushed_rows(0, [2, 2], axis=1)
    costs = dict(seconds_per_run=0.0, seconds_per_run_region=0.0, seconds_per_launch=0.0)
    model = TransferCostModel(PAIRS, {'device_pair': 1.0}, window_capacity={'device_pair': 32.0}, **costs)
    slower = replace(model, kernel_window_capacity={'device_pair': 16.0})
    for by_kernel in (columns, replace(columns, fused=True), replace(rows, fused=True)):
        assert estimate_seconds([by_kernel], model) == pytest.approx(2 * 32 / 32)
        assert estimate_seconds([by_kernel], slower) == pytest.approx(2 * 32 / 16)
    assert estimate_seconds([rows], slower) == pytest.approx(2 * 32 / 32)
    with pytest.raises(AffineTransferError, match="no kernel window capacity for 'device_pair'"):
        estimate_seconds([columns], replace(model, kernel_window_capacity={'network_send': 1.0}))


def test_a_shared_resource_is_busy_for_plain_and_kernel_copies_at_their_own_capacities():
    # Processes 1 and 2 each pull a row half at 32 B/s and a strided column half at 16 B/s from process 0, 32 bytes
    # each: 1 + 2 s over links of their own, and twice that through process 0's one port.
    rows, columns = _pushed_rows(0, [2, 2]), _pushed_rows(0, [2, 2], axis=1)
    pulled = replace(rows, plans=[*rows.plans, *columns.plans], window_locations=[({0}, set())] * 2)
    costs = dict(seconds_per_run=0.0, seconds_per_run_region=0.0)
    model = TransferCostModel(PAIRS, {'device_pair': 32.0}, kernel_window_capacity={'device_pair': 16.0}, **costs)
    assert estimate_seconds([pulled], model) == pytest.approx(1 + 2)
    port = node_route({0: 0, 1: 0, 2: 0}, ('device_send', ))
    model = TransferCostModel(port, {'device_send': 32.0}, kernel_window_capacity={'device_send': 16.0}, **costs)
    assert estimate_seconds([pulled], model) == pytest.approx(2 * (1 + 2))


def test_a_process_starts_its_window_copies_without_waiting_for_its_peers():
    # Process 0 copies one column half within its own memory, 32 bytes at 32 B/s, and process 1 pulls the other through
    # the window, 32 bytes at 16 B/s. Nothing orders the two before the barrier, so the slower one sets the time.
    stage = replace(_two_column_halves(),
                    endpoints=TransferEndpoints({0: 0}, {
                        0: 0,
                        1: 1
                    }),
                    prepared=True,
                    window_locations=[({0}, set())])
    model = TransferCostModel(PAIRS, {'device_pair': 16.0},
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              seconds_per_window_barrier=0.5,
                              copy_capacity=32.0)
    assert estimate_seconds([stage], model) == pytest.approx(0.5 + max(32 / 32, 32 / 16))
    # Pushed instead, both are process 0's work, one after the other.
    pushed = replace(stage, window_locations=[(set(), {1})])
    assert estimate_seconds([pushed], model) == pytest.approx(0.5 + 32 / 32 + 32 / 16)


def test_window_copies_of_different_processes_share_only_the_resources_they_name():
    # Processes 1 and 2 each pull their 32 bytes from process 0: at once over separate links, 1 s; through
    # process 0's one 32 B/s port, 2 s.
    pulled = replace(_two_column_halves(), prepared=True, window_locations=[({0}, set())])
    costs = dict(seconds_per_run=0.0, seconds_per_run_region=0.0)
    assert estimate_seconds([pulled], TransferCostModel(PAIRS, {'device_pair': 32.0}, **costs)) == pytest.approx(1.0)
    port = TransferCostModel(node_route({0: 0, 1: 0, 2: 0}, ('device_send', )), {'device_send': 32.0}, **costs)
    assert estimate_seconds([pulled], port) == pytest.approx(2.0)
    # A second link that each has for itself does not change that.
    links = {'device_receive': 32.0, 'device_send': 32.0}
    both = TransferCostModel(node_route({0: 0, 1: 0, 2: 0}, ('device_receive', 'device_send')), links, **costs)
    assert estimate_seconds([pulled], both) == pytest.approx(2.0)


def test_a_shared_resource_idles_until_a_process_that_starts_late_copies():
    # Process 3 pulls 32 bytes from process 0 at once. Processes 1 and 2 first copy 128 bytes of their own at 32 B/s,
    # 4 s, and then pull 64 bytes each.
    own = contiguous_split_map((17, 4), [1, 8, 8], 0)
    shared = plan_transfer(contiguous_split_map((9, 4), [1, 4, 4], 0), replicated_map((9, 4), 1))
    stage = TransferStage([plan_transfer(own, own), shared],
                          TransferEndpoints({
                              0: 0,
                              1: 1,
                              2: 2
                          }, {
                              0: 3,
                              1: 1,
                              2: 2
                          }),
                          4,
                          prepared=True,
                          window_locations=[({0}, set())] * 2)
    nodes = dict.fromkeys(range(4), 0)
    costs = dict(seconds_per_run=0.0, seconds_per_run_region=0.0, copy_capacity=32.0)
    # Over links of their own the late pulls take 2 s each.
    links = TransferCostModel(node_route(nodes, ('device_pair', )), {'device_pair': 32.0}, **costs)
    assert estimate_seconds([stage], links) == pytest.approx(4 + 2)
    # Process 0's one port is free from 1 s to 4 s, and then carries both of them.
    port = TransferCostModel(node_route(nodes, ('device_send', )), {'device_send': 32.0}, **costs)
    assert estimate_seconds([stage], port) == pytest.approx(4 + 2 + 2)


def test_a_prepared_run_pays_for_every_buffer_it_checks():
    # Process 1 holds a source and the target of each plan: 2 buffers for one plan and 6 for three, against
    # process 0's 1 and 3. A one-shot call has no such check to price.
    stage = _row_halves_into_process_1()
    model = TransferCostModel(TWO_PAIRED, {'device_pair': 1e18},
                              seconds_per_run=0.25,
                              seconds_per_run_region=0.0,
                              seconds_per_buffer=0.5)
    assert estimate_seconds([stage], model) == pytest.approx(0.25 + 2 * 0.5)
    three = replace(stage, plans=[stage.plans[0]] * 3)
    assert estimate_seconds([three], model) == pytest.approx(0.25 + 6 * 0.5)
    assert estimate_seconds([replace(three, prepared=False)], model) == pytest.approx(0.0)
    # On a third process the target is one buffer, though it is read from two sources.
    elsewhere = TransferStage(stage.plans, TransferEndpoints({0: 0, 1: 1}, {0: 2}), 4, stage.budget, prepared=True)
    assert estimate_seconds([elsewhere], replace(model, route=PAIRS)) == pytest.approx(0.25 + 1 * 0.5)


def test_a_prepared_run_copies_a_region_for_less_than_a_one_shot_call():
    # Process 0 copies two regions. A prepared run built their views once, so each costs only its launch.
    stage = _two_column_halves()
    model = TransferCostModel(PAIRS, {'device_pair': 1e18},
                              seconds_per_region=1.0,
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.25)
    assert estimate_seconds([stage], model) == pytest.approx(2 * 1.0)
    assert estimate_seconds([replace(stage, prepared=True)], model) == pytest.approx(2 * 0.25)


# Two hosts: processes 0 and 1 on one, 2 and 3 on the other.
TWO_HOSTS = node_route({0: 0, 1: 0, 2: 1, 3: 1}, ('device_pair', ))


def _put_model(**fields):
    network = {'network_send': 32.0, 'network_receive': 32.0}
    model = TransferCostModel(TWO_HOSTS, {
        'network_send': 1e18,
        'network_receive': 1e18,
        'device_pair': 32.0
    },
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.1,
                              seconds_per_window_barrier=0.5,
                              put_capacity=network)
    return replace(model, **fields)


def _rows_from_process_0(targets, axis=0, **window):
    """Process 0's copy of a 4 x 4 float32 parameter, cut along ``axis``, into a window on each target process."""
    sizes = [4 // len(targets)] * len(targets)
    plan = plan_transfer(contiguous_split_map((4, 4), sizes, axis), replicated_map((4, 4), 1))
    locations = [({0}, set(range(len(targets))))]
    return TransferStage([plan],
                         TransferEndpoints({0: 0}, dict(enumerate(targets))),
                         4,
                         prepared=True,
                         window_locations=locations,
                         window_hosts=(0, 0, 2, 2),
                         window_puts=True,
                         **window)


def test_a_put_takes_its_bytes_at_the_put_capacity():
    # 64 bytes at 32 B/s, one put, and the barrier; no message and no copy launch.
    stage = _rows_from_process_0([2])
    assert estimate_seconds([stage], _put_model(seconds_per_put=0.25)) == pytest.approx(0.5 + 64 / 32 + 0.25)


def test_puts_to_two_peers_share_the_senders_network():
    # 32 bytes to each of two receivers at once: the receivers take 1 s each, and the one sender 2 s.
    stage = _rows_from_process_0([2, 3])
    assert estimate_seconds([stage], _put_model()) == pytest.approx(0.5 + 64 / 32)
    fast_sender = _put_model(put_capacity={'network_send': 1e18, 'network_receive': 32.0})
    assert estimate_seconds([stage], fast_sender) == pytest.approx(0.5 + 32 / 32)


def test_puts_overlap_the_copies_a_window_makes_inside_a_host():
    # Process 0 puts one half to the other host while its peer copies the other half in place: 32 bytes each, at
    # 32 B/s over the network and 16 B/s inside the host, so the slower one counts.
    stage = _rows_from_process_0([1, 2])
    assert estimate_seconds([stage], _put_model()) == pytest.approx(0.5 + max(0.1, 32 / 32))
    slow_links = _put_model(window_capacity={'device_pair': 16.0})
    assert estimate_seconds([stage], slow_links) == pytest.approx(0.5 + 32 / 16)


def test_packed_operations_pay_their_copies_before_and_after_the_put():
    # Column halves are strided at the source, so each is packed on process 0, put as one run and unpacked.
    stage = _rows_from_process_0([2, 3], axis=1, window_pack_bytes=1024)
    assert estimate_seconds([stage], _put_model()) == pytest.approx(0.5 + 2 * 0.1 + 64 / 32 + 1 * 0.1)
    # Fused, all of a process's packs are one launch, and so are its unpacks.
    fused = replace(stage, fused=True)
    assert estimate_seconds([fused], _put_model(seconds_per_launch=0.01)) == pytest.approx(0.5 + 0.01 + 64 / 32 + 0.01)


def test_packing_takes_the_device_as_long_as_its_copies_do():
    # Process 0 packs 64 bytes and each receiver unpacks 32, at 32 B/s and 0.25 s a region, which takes longer than
    # launching the copies.
    stage = _rows_from_process_0([2, 3], axis=1, window_pack_bytes=1024)
    model = _put_model(copy_capacity=32.0, device_seconds_per_region=0.25, seconds_per_launch=0.01)
    packed, unpacked = 2 * 0.25 + 64 / 32, 1 * 0.25 + 32 / 32
    assert estimate_seconds([stage], model) == pytest.approx(0.5 + packed + 64 / 32 + unpacked)
    # A fused kernel copies the regions of a list at once.
    assert estimate_seconds([replace(stage, fused=True)], model) == pytest.approx(0.5 + 64 / 32 + 64 / 32 + 32 / 32)


def test_a_receiver_unpacks_while_other_processes_still_copy():
    # Process 1 pulls 32 bytes from process 0 at 4 B/s, 8 s. Meanwhile process 0 packs the other 32 bytes for process 2
    # at 8 B/s, puts them at 32 B/s, and process 2 unpacks them: 4 + 1 + 4 s.
    stage = _rows_from_process_0([1, 2], axis=1, window_pack_bytes=1024)
    model = _put_model(window_capacity={'device_pair': 4.0}, copy_capacity=8.0)
    assert estimate_seconds([stage], model) == pytest.approx(0.5 + 4 + 1 + 4)
    slower = replace(model, window_capacity={'device_pair': 2.0})
    assert estimate_seconds([stage], slower) == pytest.approx(0.5 + 16)


def test_a_receiver_unpacks_once_its_own_puts_have_landed():
    # Process 0 packs 48 bytes for process 2 and 16 for process 3 at 16 B/s, 4 s, and puts process 3 another 64 as they
    # lie. Each receiver takes 32 B/s, so process 2 has its bytes after 1.5 s and unpacks for 3 s, while process 3
    # waits 2.5 s and unpacks for 1 s.
    stage = _rows_from_process_0([2, 3], axis=1, window_pack_bytes=1024)
    whole = replicated_map((4, 4), 1)
    plans = [
        plan_transfer(contiguous_split_map((4, 4), [3, 1], 1), whole),
        plan_transfer(contiguous_split_map((4, 4), [0, 4], 0), whole),
    ]
    stage = replace(stage, plans=plans, window_locations=[({0}, {0, 1})] * 2)
    model = _put_model(copy_capacity=16.0, put_capacity={'network_send': 1e18, 'network_receive': 32.0})
    assert estimate_seconds([stage], model) == pytest.approx(0.5 + 4 + max(1.5 + 3, 2.5 + 1))


def test_a_receiver_waits_for_the_last_of_the_processes_that_put_into_its_window():
    # Process 0 puts 32 bytes into process 2's window as they lie. Process 1 first packs 64 bytes at 32 B/s, 2 s, then
    # makes two puts, 48 bytes to process 2 and 16 to process 3. Both send at 16 B/s, so process 1's puts land last,
    # and then process 2 unpacks its 48 bytes.
    whole = plan_transfer(contiguous_split_map((2, 4), [2, 0], 0), contiguous_split_map((2, 4), [2, 0], 0))
    columns = plan_transfer(contiguous_split_map((4, 4), [3, 1], 1), contiguous_split_map((4, 4), [0, 4], 0))
    stage = TransferStage([whole, columns],
                          TransferEndpoints({
                              0: 0,
                              1: 1
                          }, {
                              0: 2,
                              1: 3
                          }),
                          4,
                          prepared=True,
                          window_locations=[({0, 1}, {0, 1})] * 2,
                          window_hosts=(0, 0, 2, 2),
                          window_puts=True,
                          window_pack_bytes=1024)
    network = {'network_send': 16.0, 'network_receive': 32.0}
    model = _put_model(copy_capacity=32.0, put_capacity=network, seconds_per_put=0.25)
    assert estimate_seconds([stage], model) == pytest.approx(0.5 + 2 + 64 / 16 + 2 * 0.25 + 48 / 32)


def test_a_process_unpacks_after_the_window_copies_it_shares_a_resource_for():
    # Processes 1 and 2 each pull 64 bytes from process 3 through its one 32 B/s port, so both are done after 4 s.
    # Process 0 has packed 64 bytes by 2 s and put half of them to each, which they unpack at 32 B/s, 1 s.
    pulled = plan_transfer(contiguous_split_map((8, 4), [4, 4], 0), contiguous_split_map((8, 4), [8, 0], 0))
    put = plan_transfer(contiguous_split_map((4, 4), [2, 2], 1), contiguous_split_map((4, 4), [0, 4], 0))
    stage = TransferStage([pulled, put],
                          TransferEndpoints({
                              0: 3,
                              1: 0
                          }, {
                              0: 1,
                              1: 2
                          }),
                          4,
                          prepared=True,
                          window_locations=[({0, 1}, {0, 1})] * 2,
                          window_hosts=(0, 1, 1, 1),
                          window_puts=True,
                          window_pack_bytes=1024)
    network = {'network_send': 1e18, 'network_receive': 1e18}
    model = TransferCostModel(node_route(dict(enumerate(stage.window_hosts)), ('device_send', )),
                              {'device_send': 32.0},
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              copy_capacity=32.0,
                              put_capacity=network)
    assert estimate_seconds([stage], model) == pytest.approx(2 * 64 / 32 + 32 / 32)


@pytest.mark.parametrize('one, other', [(1, 2), (2, 1)])
@pytest.mark.parametrize('late, unpacks, seconds', [(0, 2, 8 + 2), (0, 0, 9), (2, 4, 6 + 4)])
def test_processes_share_a_resource_equally_while_both_use_it(one, other, late, unpacks, seconds):
    # Through process 3's one 32 B/s port, one process pulls 128 bytes and the other 160, so alone they take 4 s and 5 s.
    # Together from the start they are done after 8 s and 9 s. If the other first copies its own bytes for 2 s, the one
    # has half of its pull left when the two begin to share, and is done after 6 s. Then it unpacks what process 0 has
    # put meanwhile. It makes no difference which of the two has the lower number.
    plans = [plan_transfer(contiguous_split_map((9, 8), [4, 5, 0], 0), contiguous_split_map((9, 8), [9, 0, 0], 0))]
    if late:
        own = contiguous_split_map((late, 8), [0, late, 0], 0)
        plans.append(plan_transfer(own, contiguous_split_map((late, 8), [0, 0, late], 0)))
    if unpacks:
        rows = 2 * unpacks
        plans.append(
            plan_transfer(contiguous_split_map((rows, 5), [4, 0, 1], 1),
                          contiguous_split_map((rows, 5), [0, rows, 0], 0)))
    stage = TransferStage(plans,
                          TransferEndpoints({
                              0: 3,
                              1: 0,
                              2: other
                          }, {
                              0: one,
                              1: other,
                              2: 0
                          }),
                          4,
                          prepared=True,
                          window_locations=[({0, 1, 2}, {0, 1, 2})] * len(plans),
                          window_hosts=(0, 1, 1, 1),
                          window_puts=True,
                          window_pack_bytes=1024)
    network = {'network_send': 1e18, 'network_receive': 1e18}
    model = TransferCostModel(node_route(dict(enumerate(stage.window_hosts)), ('device_send', )),
                              {'device_send': 32.0},
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              copy_capacity=32.0,
                              put_capacity=network)
    assert estimate_seconds([stage], model) == pytest.approx(seconds)


def test_a_process_uses_a_resource_for_all_its_copies_over_it():
    # Process 0 pushes 32 bytes to each of processes 1 and 2, and process 3 as many to process 1, all over one 32 B/s bus.
    halves = plan_transfer(contiguous_split_map((4, 4), [2, 2, 0], 0), contiguous_split_map((4, 4), [4, 0], 0))
    more = plan_transfer(contiguous_split_map((2, 4), [2, 0, 0], 0), contiguous_split_map((2, 4), [0, 2], 0))
    stage = TransferStage([halves, more],
                          TransferEndpoints({
                              0: 0,
                              1: 3
                          }, {
                              0: 1,
                              1: 2,
                              2: 0
                          }),
                          4,
                          prepared=True,
                          window_locations=[(set(), {0, 1, 2})] * 2)
    model = TransferCostModel(lambda sender, receiver: [('bus', 0)], {'bus': 32.0},
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0)
    assert estimate_seconds([stage], model) == pytest.approx(3 * 32 / 32)


def test_a_put_the_model_was_not_calibrated_for_is_refused():
    with pytest.raises(AffineTransferError, match='no put_capacity'):
        estimate_seconds([_rows_from_process_0([2])], _put_model(put_capacity=None))
    with pytest.raises(AffineTransferError, match="no put capacity for 'network_receive'"):
        estimate_seconds([_rows_from_process_0([2])], _put_model(put_capacity={'network_send': 32.0}))


@pytest.mark.parametrize('mebibytes, faster', [(32, 'staged'), (512, 'put')])
def test_a_put_to_one_peer_beats_staging_only_when_it_is_large(mebibytes, faster):
    # #9149's two hosts measured 1.98 ms staged against 2.58 ms put for 32 MiB to one peer, and 30.87 against 22.52
    # for 512 MiB: a put moves its bytes faster, but the window's barrier costs about a millisecond.
    model = TransferCostModel(TWO_HOSTS, {
        'network_send': 17.4e9,
        'network_receive': 17.4e9
    },
                              put_capacity={
                                  'network_send': 23.8e9,
                                  'network_receive': 23.8e9
                              },
                              seconds_per_run=0.0,
                              seconds_per_run_region=0.0,
                              seconds_per_window_barrier=1.2e-3)
    plan = plan_transfer(replicated_map((mebibytes, 1 << 18), 1), replicated_map((mebibytes, 1 << 18), 1))
    staged = TransferStage([plan], TransferEndpoints({0: 0}, {0: 2}), 4, prepared=True)
    put = replace(staged, window_locations=[({0}, {0})], window_hosts=(0, 0, 2, 2), window_puts=True)
    assert cheapest({'staged': [staged], 'put': [put]}, model).name == faster
