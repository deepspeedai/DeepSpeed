Affine Shard Transfers
======================

AutoTP and AutoEP both describe the shards they create with affine maps from
``deepspeed.checkpoint.affine``. ``deepspeed.checkpoint.affine_transfer``
plans how to move a parameter from one such sharding to another, and
``deepspeed.checkpoint.affine_transfer_executor`` executes that plan directly
into existing packed target shards without reconstructing the full logical
tensor. Neither depends on which parallelism produced the maps.

Executing affine transfers
--------------------------

Endpoint mappings use transport-group ranks and distinguish source locations
from target locations::

    from deepspeed.checkpoint.affine_transfer import plan_transfer
    from deepspeed.checkpoint.affine_transfer_executor import (
        StagingBudget, TransferEndpoints, execute_transfer)

    plan = plan_transfer(target_map, source_map)
    execute_transfer(plan, local_sources, local_targets,
                     TransferEndpoints(source_bindings, target_bindings),
                     dtype, StagingBudget(bytes_per_peer=8 << 20))

The planner sweeps the axis with the most distinct source origins.
``plan.statistics.pair_checks`` counts source regions and target pieces paired
because their intervals overlap on that axis. Each such pair counts against
``PlanBudget.max_pair_checks`` even if the boxes are disjoint on another axis.
For a flat ZeRO partition, every candidate gives a nonempty intersection.

Use ``execute_transfers`` with uniquely keyed ``TransferRequest`` objects to pack
multiple parameters into peer messages. Each process supplies only its own
contiguous buffers; strided plan regions and buffer storage offsets are retained.
Conjugate and negative views are refused; pass them resolved.
All participants must agree on requests, endpoints, dtype and staging budget.
Preflight refusal leaves targets untouched. Return guarantees target readiness;
a transport failure after payload begins can leave partially written targets.
The budget applies to each peer direction, not total device memory. Weights must
remain frozen during transfer; optimizer migration and live AutoEP swaps are outside
this API. Maintenance contact: ``@00z5a``.

Repeated transfers
------------------

A weight sync moves the same batch every step. ``prepare_transfers`` does
everything ``execute_transfers`` does before data moves -- validation, the
schedule agreement, the staging arenas and a view of every region each round
packs, unpacks or copies locally -- once, and returns a handle whose ``run`` only
moves data::

    from deepspeed.checkpoint.affine_transfer_executor import prepare_transfers

    prepared = prepare_transfers(build_requests(), endpoints, dtype, budget)
    for step in steps:
        ...  # update the source buffers in place
        prepared.run(build_requests())

Here ``build_requests`` stands for building the requests from the live state,
for example with fresh ``zero_param_storage_shard`` views.
``prepare_transfers`` is collective and refuses a batch exactly as
``execute_transfers`` does; ``execute_transfers`` runs the same preflight but
builds each round's views only when it reaches that round, and keeps none of
them. The handle keeps the buffers it was prepared with and its arenas stay
allocated, so buffers must stay where they are and every process must run the
handle the same number of times. By default ``run`` checks both before any data
moves, with one small all-gather: if a buffer moved or changed shape on any
process, or the processes are not running the same handle for the same time,
every process raises and the batch has to be prepared again. Aliases between
buffers are decided at prepare as well, including which local copies are dropped
because source and target are the same memory, as a relay band held as a view
of its own destination is; a moved buffer is refused rather than run on that
decision.

``run(requests)`` checks the requests it is given; ``run()`` checks the tensors
the handle holds, which catches a buffer re-pointed in place (``.data = ...``)
but not a view taken before its storage moved. ``zero_param_storage_shard``
returns such a view, and ZeRO-3 ``reload_states`` re-points the partition behind
it, so a handle over these views needs the rebuilt requests to notice the move.
The handle also keeps every buffer it holds allocated: drop it before
``offload_states`` if the partitions' memory should be freed, and prepare the
batch again after ``reload_states``. ``run(check=False)`` skips the all-gather,
so every process must pass the same ``check``.

Each round packs and unpacks many small strided regions, one ``copy_`` per
region by default. ``prepare_transfers(..., copier=fused_copies)`` from
``deepspeed.checkpoint.affine_transfer_copy`` instead builds, at prepare time, a
table of every region a copy list touches and moves the whole list with one
Triton launch per alignment class. It applies to CUDA and XPU tensors whose
elements are 1, 2, 4 or 8 bytes when Triton is available and otherwise falls
back to ``copy_``; the copies are
bitwise, so the result matches the default copier exactly. Building the table
compiles the kernel once, which makes prepare slower, so it pays off only for
handles that run many times.

Symmetric-memory windows
------------------------

Processes whose devices can address each other's memory (one node over PCIe,
NVLink or Xe Link) can skip staging altogether. A ``TransferWindow`` is a
symmetric-memory pool, created collectively once; shards carved from it with
``window.tensor(shape, dtype)`` are published to the group by
``prepare_transfers``. An operation between two processes whose source or
target lies in a window is then copied in place by one of them -- the target
pulls, or the source pushes; ``direction`` decides when both lie in a window --
with no message, arena or budget. Everything else runs as before::

    from deepspeed.checkpoint.affine_transfer_executor import TransferWindow

    window = TransferWindow(nbytes, group=group, direction='pull')
    prepared = prepare_transfers(requests, endpoints, dtype, budget, group, window=window)

Every process must pass the same window. Windows that disagree, a window passed
on some processes and not on others, and a process that cannot allocate its
window memory are refused on every process. A failure inside the symmetric-memory
rendezvous itself is not, and leaves the others waiting. The
handle keeps a view of each
region it copies, peer memory included. A run with window copies anywhere in
the group ends with a group barrier, so no peer touches a window shard while
another copies it, and ``TransferStats.mapped_bytes`` reports what this process
copied. ``schedule_transfers`` cannot see buffers, so pass the window's
locations per plan as ``window_locations`` to leave those operations out of the
rounds it reports.

Every process in the group must choose the same ``puts`` mode. The window
takes the largest ``nbytes`` and the largest ``pack_bytes`` requested by any
process, rounding each up to a multiple of 512 bytes. Their sum must fit in a
signed 64-bit integer. A zero-capacity window keeps one byte for registration
and probing. That byte is unavailable to shards.

A window whose group spans hosts needs torch symmetric memory from the
accelerator's communication backend (NCCL on CUDA), since its puts go through
the group's communicator; elsewhere such a window is refused on every process.
With ``puts=True`` or ``puts='auto'``, each process probes the backend by
sending one byte to its neighbour during construction. If the probe returns
an error on any process, ``True`` rejects the window and ``'auto'`` sets
``window.puts`` to ``False`` on every process. Inspect
``window.puts_degraded_reason`` for the cause. This fallback requires all
processes to finish the probe. A process that never reaches the first
collective put can leave its peers waiting. The default ``puts=False``
skips the probe.

That backend is process-wide, so create the window before any other symmetric
memory in the process. The backend then reports which windows each process has mapped:
processes that map each other -- on one host, or on hosts that share a
device-link domain such as NVLink -- still copy in place, and the window's ``hosts`` names
the first process of each such domain. Operations between domains are staged.
With ``TransferWindow(..., puts=True)``, an operation between domains whose
source and target are both packed regions of window shards is instead a
one-sided \*CCL put from the source. Chunks adjacent on both sides are coalesced
into one put, all of a process's puts are issued in one \*CCL group call so they
proceed to every peer at once, and the target waits for one signal per put
before the closing barrier. Puts are faster than staging when a process sends
a large volume, or many small parameters, to one peer on another domain, since
one put covers parameters that lie next to each other in both windows while
staging packs each. Sending little to one peer, staging is faster, because a
run with puts pays group barriers that a staged run does not; when every process
sends to many peers, neither wins consistently. This is why puts are opt-in. Issuing the puts in one
group call rather than one by one matters most when a process puts to many
peers. ``puts='auto'`` therefore puts only from
a process whose operations between domains all go to one peer and carry at
least ``TransferWindow.AUTO_PUT_BYTES`` (256 MiB) or
``TransferWindow.AUTO_PUT_PARAMETERS`` (64) parameters, and stages everything
else; every process decides from the whole batch, so they agree. A put cannot
be rolled back: an error after one is issued may leave its target partly
written, and \*CCL treats it as fatal to the communicator.

Operations between domains that are not direct puts -- typically a strided
region such as rows sent to a column split -- can also skip the staged rounds
with ``TransferWindow(..., puts=True, pack_bytes=N)``. The aligned reserve
follows the shards at the same offset on every process. Each pair of
processes on different domains gets one slot in both reserves while they fit:
the sender packs all its operations to that peer into its slot, puts the slot
in one piece into the receiver's slot, and the receiver unpacks it after the
signal. Pairs that do not fit are staged. Packing a strided transfer into one
put per pair is usually faster than staging it, and faster than putting only
the packed pieces and staging the rest. Pass the window's ``hosts``,
``puts`` and ``pack_bytes`` to ``schedule_transfers`` as ``window_hosts``,
``window_puts`` and ``window_pack_bytes``.

Planning a sync with replica policies
-------------------------------------

``plan_transfers`` plans every parameter of one sync and hands one replica policy every request at
once, so a cost-aware policy can balance load over all of it::

    from deepspeed.checkpoint.affine_replica_policy import local_first_least_loaded
    from deepspeed.checkpoint.affine_transfer import plan_transfers

    plans = plan_transfers(pairs,
                           source_processes=source_processes,
                           target_processes=target_processes,
                           element_size=element_size,
                           min_split_bytes=1 << 20,
                           replica_policy=local_first_least_loaded)

``pairs`` maps a parameter name to its ``(target_map, source_map)``. Every pair is validated as in
``plan_transfer``, and ``limits`` applies to each parameter on its own.

The policy receives one ``ReplicaRequest`` per intersection of a target piece with a source
region, in a fixed order, and returns one answer per request. A request names the parameter, the
target location, the region's ``logical_origin``, ``shape``, target offset and strides, and every
validated holder as a ``ReplicaCandidate``. ``source_processes`` and ``target_processes`` map plan
locations to processes, so a policy can tell a local copy from a transfer; without them the
process fields are ``None``. ``element_size`` gives bytes per element for every parameter in
``pairs``, which fills ``bytes`` and is required by ``min_split_bytes``; a missing or non-positive
entry is refused before the policy runs.

An answer is the location of one validated holder, or ``ReplicaPart`` objects that cut the region
along axis 0 and name a holder for each cut. The planner refuses an answer unless there is one per
request, every location is a validated holder of that request, and the parts tile the request
exactly along axis 0; a split is also refused when a part is under ``min_split_bytes``, and a
parameter is refused when its parts exceed ``PlanBudget.max_pair_checks``. Such refusals raise
``InvalidReplicaPolicyError`` before any segment is emitted.

``deepspeed.checkpoint.affine_replica_policy`` provides ``first_holder`` (``plan_transfer``'s
default), ``local_first_least_loaded`` (the default here) and ``per_request``, which runs a
per-request ``replica_selector`` as a batch policy. Every rank must return the same answers, so
cost inputs must come from data every rank shares, such as a link calibration gathered across
ranks, never from a rank-local measurement.

``least_time`` reads each region from the holder whose links a calibrated cost model (see
`Choosing between plans`_) expects to finish soonest::

    from deepspeed.checkpoint.affine_replica_policy import least_time
    from deepspeed.checkpoint.affine_transfer_cost import TransferCostModel, node_route

    model = TransferCostModel(node_route(node_of_process), capacity)
    plans = plan_transfers(pairs,
                           source_processes=source_processes,
                           target_processes=target_processes,
                           element_size=element_size,
                           replica_policy=least_time(model))

The model's route is where the topology enters: across nodes a message occupies the sender's
``network_send`` and the receiver's ``network_receive``, so a holder on the target's node wins
when the network is slower. Regions that only one process holds are counted first, since that load
cannot move; the others are assigned largest first, each to the holder after which the resources it
touches finish soonest, and a local copy always wins. Where the model sees no difference, the holder
that has been assigned fewer bytes sends, since a sender's copies queue on it whatever links the model
describes. ``least_time(model, min_split_bytes=...)``
may also cut a region along axis 0 over several holders when that finishes sooner, as when each
GPU pair has its own NVLink; no part is smaller than ``min_split_bytes``, which ``plan_transfers``
should be given too, and a cut that would only queue on the receiver's link is never taken. It
needs ``source_processes``, ``target_processes`` and ``element_size``. Maintenance contact:
``@Achyuthan-S``.

Several layouts as one source
-----------------------------

A parameter can be held in two layouts at once, such as a trainer's ZeRO-3
partitions and an inference shard that is still current.
``union_affine_maps`` from ``deepspeed.checkpoint.affine`` merges their maps into
one source map, so the planner can read each block from any layout that holds
it. Each layout uses its own locations, one per buffer, and
``TransferEndpoints`` may bind several locations to one process::

    from deepspeed.checkpoint.affine import union_affine_maps
    from deepspeed.checkpoint.affine_transfer import PlanBudget, plan_transfer

    source_map = union_affine_maps([zero3_storage_map, surviving_shard_map])
    # A union is cut at every layout's edges, so it has more pieces than either layout.
    plan = plan_transfer(target_map, source_map, PlanBudget(max_pieces_per_map=1 << 16))

Pieces are cut where the layouts' blocks meet and keep their strides, so each
buffer is read as it is stored. A ZeRO-3 block that a column edge cuts across
several rows keeps its row-major strides and is read as a strided flat shard.

The union's piece count grows with the number of partitions times the edges
each one crosses, so it can exceed the default ``PlanBudget``, which allows
4,096 pieces per map. For a (4096, 4096) parameter, ZeRO-3 partitions plus an
8-way row split give 1,196 pieces at 200 partitions and 5,996 at 1,000; with
an 8-way column split, 6,782 and 33,976. Raise ``max_pieces_per_map`` to fit.
At 1,000 partitions with a column split, a plan into a column-split target also
needs a larger ``max_merge_checks``. Maintenance contact: ``@Achyuthan-S``.

Transport and staging
---------------------

The staging arena and ``StagingBudget`` belong to the current transport, not to
affine transfer itself. Torch point-to-point operations move one contiguous
tensor per peer per message, so a round whose regions are strided or
come from several segments is packed through a per-peer arena; a round that is
one region already contiguous in its buffer is sent or received in place. A
zero-copy transport such as GPUDirect RDMA would instead take each round's
``(offset, length)`` pairs as a scatter/gather list over registered memory. That
removes the arena copy but needs a registration lifetime this API has no place
for, so the wire contract (one packed message per peer per round) is expected to
change when such a path lands.

Host residency
~~~~~~~~~~~~~~

Buffers may live in host CPU memory -- a CPU-offloaded optimizer state, which
``zero_optimizer_storage_shard`` returns as host views -- or on the accelerator,
mixed per location and per process. A region in host memory is never put on the
wire: with a transport on the device, it is staged through that peer-direction's
arena exactly as a strided region is, and the copies that fill or empty the
arena cross the host bus. The staging bounds are therefore exactly the ones
above, with nothing added for residency: at most ``bytes_per_peer`` bytes per
active peer per direction, on the transport device. The host crossing allocates
no host memory and no device memory beyond the arena that direction already
uses. The host copies run as ``copy_`` without ``non_blocking``, which orders
them on the caller's stream and returns only once the host buffer may be reused,
so no host buffer is read or written while a copy touches it. Alias checks
compare pointer ranges within one device only, so a host buffer and a device
buffer are never judged against each other's addresses. A transport on the host
itself sends host regions in place, like any other.

Inspecting a schedule
---------------------

``schedule_transfers`` returns the schedule ``execute_transfers`` would run for
a batch, without buffers or communication, so a replica policy or cost model can
price a plan before running it::

    from deepspeed.checkpoint.affine_transfer_executor import schedule_transfers

    schedules = schedule_transfers([request.plan for request in requests],
                                   endpoints, budget, element_size)

Pass the plans in request order, since that order fixes how chunks are packed
into rounds. Each ``ProcessSchedule`` lists, per peer and direction, the rounds
with their element and chunk counts and whether the round is sent or received in
place, the staging arena each peer direction allocates, the local copies, and the
round count that ``TransferStats.rounds`` reports. ``execute_transfers`` and
``prepare_transfers`` build their rounds and arenas from the same computation,
so the two cannot drift apart.
The schedule follows the current transport described above and changes with it.

Analyzing a plan
----------------

``analyze_transfers`` reports what an ``execute_transfers`` batch will do,
without running it or communicating. It takes the same plans, endpoints,
element size and ``StagingBudget`` and reads the schedule from
``schedule_transfers``, so it can be called on one process, for example to
compare two candidate plans or budgets before choosing one::

    from deepspeed.checkpoint.affine_transfer_analysis import (analyze_transfers, expected_stats,
                                                                report_to_dict)
    from deepspeed.checkpoint.affine_transfer_calibration import node_path_of
    from deepspeed.checkpoint.affine_transfer_executor import StagingBudget

    report = analyze_transfers(plans, endpoints, element_size=2, budget=StagingBudget(256 << 20),
                               path_of=node_path_of(processes_per_node=8))
    summary = report_to_dict(report)

The report covers volume (logical, moved, local-copy and remote bytes), the
number of chunks, the distribution of segment and message sizes, the number of rounds, every
process's sent and received bytes, peers, messages, pack and unpack bytes and
staging arena size, and bytes per process pair and per path label. Each message
is labelled with ``path_of(from_process, to_process)``, and each process's local
copies with ``path_of(process, process)``, the same hook ``calibrate_links``
uses, so per-path totals can be priced with ``fit_links`` results. ``expected_stats(report, process)`` gives the ``TransferStats`` that
process will return, which makes the prediction checkable after a run. Every
field is exact except ``local_copy_bytes``, which is an upper bound: the report
sees no buffers, so it also counts local copies that ``execute_transfers`` drops
as in place (source and target the same memory at the same strides). A smaller
``local_copy_bytes`` after a run is that known difference, not a prediction
error.

Processes are the transport-group ranks ``TransferEndpoints`` binds, and the
summary records that as ``process_numbering``. Its pair and per-process figures
join with ``fit_links`` results only when ``calibrate_links`` measured the same
group, so pass the transfer's group to both.

The report only describes a plan. It does not choose replicas, rank plans or
estimate time; those decisions belong to the caller.

Calibrating links
-----------------

``calibrate_links`` measures what moving bytes costs between the processes of
a process group, the default group unless ``group`` is given, so that a cost
model or replica policy can price a plan's
messages with numbers from the machine it runs on. It only measures; it does not
plan, choose replicas, or fit anything by itself. Every process calls it and
receives the same raw samples::

    from deepspeed.checkpoint.affine_transfer_calibration import (calibrate_links, fit_links,
                                                                   node_path_of)

    calibration = calibrate_links(path_of=node_path_of(processes_per_node=8), fan_width=[1, 2, 4, 7])
    fits = fit_links(calibration)
    fits['peer_pairs'][(0, 1)]       # the link from process 0 to process 1 alone
    fits['peer_both_ways_pairs'][(0, 1)]  # the pair's completion time while 0 and 1 send to each other
    fits['relay'][('intra_node', 'inter_node')]      # receiving within a node while sending out of it
    fits['fan_in'][(0, (1, 2, 3, 4))]['inter_node']  # per-link cost while 1-4 send to 0 at once
    fits['receive'][(0, (1, 2, 3, 4))]               # process 0's aggregate rate receiving from 1-4

Five patterns are sampled at every size, 4 KiB to 256 MiB by default:

- ``local``: a device-local copy on each process, labeled ``path_of(process, process)``.
- ``peer``: each process pair alone (1 to 1), one way, and both ways at once
  (``both_ways``), as when a process sends and receives together in colocated
  resharding. A two-way exchange gives a sample per direction, labelled with
  that direction's path.
- ``relay``: every process receives from ``process - shift`` while sending to
  ``process + shift``, for every shift, as in a pipelined relay or the
  all-gather stage of one. Each sample is one process's time, labelled with
  both its ``receive_path`` and its ``send_path``.
- ``fan_out``: one root sends to ``width`` peers at once (1 to N).
- ``fan_in``: ``width`` peers send to one root at once (N to 1), measuring
  receiver contention.

``fan_width`` takes one width or a list of them; each fan sample records its
``width``. It defaults to one less than the fewest processes on any node, and at
least 1, so the default fans fit in a node however large the job is. A root's
default peers are taken from ``root + 1`` onwards, those on its node (by host
name) first. ``fan_peers(root, width)`` picks other peers, for example the
senders behind one PCIe switch or across a socket, and must return the same
peers on every process.

Each message is labelled with ``path_of(from_process, to_process)``. The default
labels only ``local`` and ``peer``; ``node_path_of`` splits ``peer`` into
``intra_node`` and ``inter_node``, and any callable can be used, for example one
that tells NVLink from PCIe pairs. ``fit_links`` pools the samples per label and
fits ``alpha + bytes / bandwidth`` to the median at each size, and
``peer_pairs`` fits each ordered pair alone, both from one-way samples;
``peer_both_ways`` and ``peer_both_ways_pairs`` do the same for the two-way
samples. Both directions of a two-way sample carry the pair's completion time,
so ``(a, b)`` and ``(b, a)`` fit the same; comparing them with the slower of the
two one-way ``peer_pairs`` fits shows what a link loses when both directions are
busy. ``relay`` is fitted per
``(receive_path, send_path)``. Fan fits are keyed by
``(root, peers)``, with the peers sorted; the width is ``len(peers)``. ``send``
and ``receive`` fit each root's own time against all the bytes it moved, giving
the root's aggregate rate with those peers, which is what a plan's per-process
sent and received bytes are priced against.

A fan finishes when the busiest resource it crosses does: a peer's link, the
root, or a link the peers share. Behind PCIe switches that depends on *which*
peers share a process more than on how many, which is why fans are not keyed by
width alone.

There, use ``peer_pairs``, label paths by topology, and choose the sender sets
to measure with ``fan_peers``; to compare several sets of one width, calibrate
once per set and concatenate the ``fan_out`` and ``fan_in`` samples before
fitting. On a uniform fabric, fits of one width can be pooled by
``len(peers)``.

Processes here are ranks of ``group``; pass the group the transfer runs on. A
plan's source and target locations are
mapped to processes by ``TransferEndpoints``, so translate through it before
joining a plan's messages with these labels. The pair and relay sweeps make
``(1.5 * world_size + 1) * (world_size - 1)`` barriered samples per size and repeat, and each
process holds up to ``(2 + max(widths)) * max(sizes)`` bytes, 2.25 GiB with the
default width at 8 processes per node and 256 MiB, so pass shorter
``sizes`` or smaller fan widths on large jobs. The numbers describe the
transport used for the measurement (torch point-to-point) on that topology.

Choosing between plans
----------------------

Plans that move the same data can differ in time by more than 5x, for example
when a node's copy crosses the network once and is then exchanged over NVLink
instead of being sent to every rank. ``affine_transfer_cost`` prices each way
of running a move from its schedule and keeps the cheapest::

    from deepspeed.checkpoint.affine_transfer_cost import (TransferCostModel, TransferStage,
                                                           cheapest, node_route)

    model = TransferCostModel(node_route(node_of_process, intra_node=('device_pair', )),
                              {'network_send': 68.4e9, 'network_receive': 23.4e9,
                               'device_pair': 52.1e9})
    choice = cheapest({'direct': [TransferStage(plans, endpoints, element_size)],
                       'relay': [TransferStage(fetch_plans, fetch_endpoints, element_size),
                                 TransferStage(spread_plans, node_endpoints, element_size)]},
                      model)

Each candidate is a list of stages, one ``execute_transfers`` call each, run one
after another. Within a call, each round costs its most loaded resource's bytes
over that resource's capacity, plus ``seconds_per_round``. The estimate follows
each process's host and device through the rounds. The host launches a copy per
region and posts the messages (``seconds_per_post`` for a round, plus
``seconds_per_message`` for each), and the device makes the copies, at
``copy_capacity`` and ``device_seconds_per_region``. So the launches of one round
overlap the bytes of the rounds before it, but a message leaves only once its own
regions are packed. The host waits for its messages every 32 rounds and at the
end, which takes ``seconds_per_wait``. Each call adds ``seconds_per_call``,
``seconds_per_segment`` for each segment of its distinct plans, and
``seconds_per_region`` for each region it moves. Costs that are left out count as
zero. ``node_route`` sends a message between nodes through
the sender's ``network_send`` and the receiver's ``network_receive``, and within
a node through ``device_send`` and ``device_receive`` (each GPU's own link, as on
NVSwitch) or ``device_pair`` (NVLink between two GPUs); any callable that names
a message's resources can replace it. ``choice.name`` is the cheapest candidate
and ``choice.seconds`` holds every estimate. A tie goes to the name that sorts
first.

A stage can also say how it runs. With ``prepared=True`` it is priced as
``PreparedTransfer.run``, which pays ``seconds_per_run`` instead of
``seconds_per_call`` and ``seconds_per_run_region`` instead of
``seconds_per_region``, since ``prepare_transfers`` already validated the batch,
agreed on it, allocated its staging and built its views, plus
``seconds_per_buffer`` for each buffer it checks. With ``fused=True`` as well,
the handle was built with ``copier=fused_copies``, and its copies cost
``seconds_per_launch`` per copy list (per round, one for the packs and one for
the unpacks, and one for the local copies) instead of a cost per region.
``window_locations`` and ``window_direction`` describe a ``TransferWindow``
passed to the call: the operations it copies in place leave the rounds, and each
process makes its own after its rounds, one after another, at
``window_capacity`` (``capacity`` when it is not given), or at
``kernel_window_capacity`` when a kernel makes them, as it does fused and
strided copies. Processes that use the same resource at the same time share it
equally. ``seconds_per_last_peer_byte`` is for machines where plain
copies queued to several peers slow down on the last one, as on four A100s with
NVLink between each pair. The barrier that ends the call takes
``seconds_per_window_barrier``. For a window across hosts,
``window_hosts``, ``window_puts`` and ``window_pack_bytes`` describe its puts:
they go out all at once, while the copies inside each host run, and take their
bytes over ``put_capacity`` plus ``seconds_per_put`` each. Packed operations add
their copies before and after, which the device makes at ``copy_capacity`` as it
does those of the staged rounds. So ``cheapest`` can weigh the same
move put and staged for a given machine, where ``puts='auto'`` uses fixed
thresholds. A model without ``seconds_per_run``, ``seconds_per_run_region``,
``seconds_per_launch`` or ``put_capacity`` refuses the stages that need them
instead of guessing.

The capacities and costs are calibrated for each machine, transport
configuration and executor. Every rank must build the same model and the same
candidates, so that every rank chooses the same plan. A plan's one-time
preparation, and overlap between two stages, are not priced yet, so make the
plain ``execute_transfers`` a candidate only when nothing will be prepared. A
weight sync that chooses with ``cheapest`` itself is planned in
`#9239 <https://github.com/deepspeedai/DeepSpeed/issues/9239>`__.

``cheapest_plans`` builds the candidates from replica policies: it plans the
move once with each policy and prices each result as one call::

    from deepspeed.checkpoint.affine_replica_policy import least_time, local_first_least_loaded
    from deepspeed.checkpoint.affine_transfer_cost import cheapest_plans

    plans, choice = cheapest_plans(pairs, model,
                                   {'default': local_first_least_loaded,
                                    'least_time': least_time(model, min_split_bytes=1 << 20)},
                                   source_processes=source_processes,
                                   target_processes=target_processes,
                                   element_size=2,
                                   min_split_bytes=1 << 20)

When the replicas agree, every candidate moves the same data, since
``plan_transfers`` checks every answer, and the estimate counts the rounds and
copy launches that
``least_time`` does not see. ``element_size`` is one value because one call
moves one dtype. ``order`` names the parameters in the order they are handed to
``execute_transfers``, since that order packs their chunks into rounds; it
defaults to sorted names. Maintenance contact: ``@Achyuthan-S``.

Relaying inside a node
----------------------

When several processes of a node need the same block, as the engines of a
rollout do, a direct plan sends it across the network once for each of them.
``affine_relay`` plans the same move as two calls: the first brings each element
to every node that needs it once, and the second spreads it inside the nodes::

    from deepspeed.checkpoint.affine_relay import plan_relay_transfers

    relay = plan_relay_transfers(pairs, node_of_process, source_processes=source_processes,
                                 target_processes=target_processes)
    prepared = relay.prepare(sources, targets, dtype, node_group=node_group)
    prepared.run()  # after each optimizer step

``pairs`` and the process mappings are those of ``plan_transfers``, and
``node_of_process`` maps every process to its node. The first call puts a part of
each block in its final place in every target that needs it, and the second one
copies the parts between them, so a relay needs no buffers of its own beside the
staging. A parameter that no node needs twice goes directly, in the first call. The
targets must not share memory with each other or with a source.

``prepare`` agrees on both calls over the whole group: if one process cannot make
its part of either, every process refuses. ``run`` makes one check for both, so
if a buffer has moved, every process refuses before any data moves. Prepare again
then. Views such as ``zero_param_storage_shard`` returns are rebuilt from the live
state and passed as ``run(sources, targets)``, as for ``PreparedTransfer.run``.

``node_group`` is a group of just the processes of this process's node
(``dist.new_group``), and the second call runs over it. Every process passes one,
also on a node without targets. Without it, the second call runs over the same
group as the first. With NCCL that can be slower, because a group in which some
peers are behind the network can give each pair of GPUs fewer channels, also
inside a node.

A relay pays when the network is the slower link. ``relay.stages(element_size)``
gives its two calls in the form ``cheapest`` compares with a direct plan. The
GPUs of a node often share one network card, while ``node_route`` gives each its
own; a route that names the node instead prices that::

    def route(sender, receiver):
        source, target = node_of_process[sender], node_of_process[receiver]
        if source != target:
            return (('network_send', source), ('network_receive', target))
        return (('device_pair', sender, receiver), )

The model has one speed for the links inside a node. Measure it in the group the
second call runs over, with ``calibrate_links(group=node_group)`` when that is a
group of the node; measured over all nodes, it can make a relay look slower than
it is. Each node then has a result of its own, so share one of them with every
process: all of them must build the same model. Maintenance contact:
``@Achyuthan-S``.

Refreshing an inference copy
----------------------------

A rollout engine that generates with its own tensor-parallel copy of a ZeRO
model refreshes that copy after every optimizer step.
``deepspeed.runtime.rollout.affine_weight_sync`` does it shard to shard: no
rank gathers a whole parameter. Both sides are maps keyed by global rank, also
when the copies run over a custom process group, unless ``ranks='group'`` keys
them by that group's ranks (see below). The trainer side comes from
``zero_param_shaped_storage_map`` (``autotp_storage_affine_maps`` should serve
for an AutoTP model, but that is not tested yet). The inference side is a
tensor-parallel layout held by every replica, from
``replicated_layout_map``::

    from deepspeed.checkpoint.affine import contiguous_split_map
    from deepspeed.checkpoint.zero_affine import zero_param_storage_shard
    from deepspeed.runtime.rollout.affine_weight_sync import (
        AffineWeightSync, WeightArena, replicated_layout_map,
        zero_param_shaped_storage_map)

    replicas = [[0, 1], [2, 3]]  # two replicas of TP=2
    layouts = {name: contiguous_split_map(...) for name in names}
    params = dict(engine.module.named_parameters())
    sync = AffineWeightSync(
        {name: zero_param_shaped_storage_map(params[name]) for name in names},
        {name: replicated_layout_map(layouts[name], replicas) for name in names},
        torch.bfloat16)
    arena = WeightArena({name: layouts[name].shard_shapes[tp_rank] for name in names},
                        torch.bfloat16, device)

    engine.empty_partition_cache()  # ZeRO-3: release gathered copies first
    sync.sync({name: zero_param_storage_shard(params[name]) for name in names},
              dict(arena.items()))

ZeRO-3 keeps a small parameter that ``stage3_param_persistence_threshold`` makes
persistent gathered on every rank of its partition group, and gathers it again
after every step, so such a parameter can be read from that copy instead of its
partitions, without ``engine.empty_partition_cache()``: its source map is
``zero3_gathered_copy_affine_map(param)``, in which every rank holds the whole
parameter, and its buffer is ``zero3_gathered_copy_shard(param)``. A target on a
rank of the group then copies from its own process. The copy is only ever read:
the partitions remain the parameter, and a write to the copy would be lost at
the next gather. It moves to new memory at every gather, so take its shard after
each step, as ``run`` with fresh requests requires. A parameter that is not
persistent is refused, since nothing gathers it again after a step.

Plans are made once, when the sync is built, without communication.
``plan_transfers`` plans every parameter at once, with ``replica_policy``
(``local_first_least_loaded`` by default): a block that several ranks hold is
read from the target's own process if that process holds it, and otherwise from
the holder that sends the least so far, over all parameters; local copies do not
count as load. The choice changes only the cost: replicas hold the same values,
so every choice writes the same bits. ``sync``
is collective: it runs every parameter's copies as one ``execute_transfers``
batch, and a rank that lacks one of its shards makes every rank refuse the batch
before any data moves. To sync many times without validating and laying out the
batch again, prepare it once: ``sync.prepare(sync.requests(sources, targets))``
returns the ``PreparedTransfer`` of ``prepare_transfers``, and each
``run(sync.requests(sources, targets))`` then moves what ``sync`` moves. The
requests passed to ``run`` let it check that no shard has moved since the batch
was prepared; if one has, as after ``reload_states()``, every rank refuses the
run before any data moves, and the batch is prepared again. ``WeightArena`` keeps a
rank's shards as views of one buffer that is never reallocated, and the
executor writes targets in place. A CUDA graph captured on the arena therefore
reads the new weights after every sync. Maintenance contact: ``@LiRunGuo``.

Syncing from an engine
----------------------

``deepspeed.runtime.rollout.weight_sync.weight_sync`` takes the trainer's side
from a ZeRO engine, so the caller passes only the inference layout and, at each
sync, the inference shards::

    from deepspeed.runtime.rollout.affine_weight_sync import WeightArena
    from deepspeed.runtime.rollout.weight_sync import weight_sync

    # engine is None off the trainer
    sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
    arena = WeightArena({name: layouts[name].shard_shapes[tp_rank] for name in layouts},
                        torch.bfloat16, device)
    sync(dict(arena.items()))  # after each optimizer step; {} off the replicas

``layouts`` names every parameter of the engine, so that none is left stale.
The ranks without an engine receive its storage maps once, when the sync is
built. The first call prepares the batch with ``prepare_transfers``, and later
calls only move data, from the trainer's shards resolved again at every call. If
a shard moved since the batch was prepared, as ``reload_states()`` moves ZeRO-3
partitions, every rank refuses that run before any data moves, and the call
prepares again. The prepared batch keeps its buffers allocated: call
``release()`` before ``offload_states()`` so that the memory is freed, or
``release_staging()`` to free only the staging buffers between syncs. Every rank
of the group calls the sync and ``release()`` at the same points. The engine
uses ZeRO over data parallelism alone, on every rank or on some of them. On some
of them it needs an ``mpu`` with its data-parallel group, and a ZeRO-3 model built
under ``zero.Init`` takes the same group as ``data_parallel_group``.

``Zero3Repartition``, described below, can move the engine between sets of ranks.
Make one sync for each set: while the engine is on other ranks than a sync was
made for, every rank refuses that sync. Call its ``release()`` before the move
too, so that the old partitions are freed.

The engine's ``affine_transfer`` config sets how much each rank
may stage per peer (``staging_bytes_per_peer``) and whether each sync is checked
(``verify``). The ranks without an engine receive these settings with the storage
maps. With ``verify``, every call ends by digesting each copied region where it was
read and where it was written, and raises on every rank, naming the parameters, if
any two differ. That reads every copied element once more on each side, sends
eight bytes for every 4 MiB, and keeps a buffer of up to 64 MiB on the device, so
it is off by default.

``calibration_file`` names a link calibration to choose holders by. Measure it once
per cluster, on at least two nodes so that it includes the network::

    from deepspeed.checkpoint.affine_transfer_calibration import calibrate_links, node_path_of

    calibration = calibrate_links(path_of=node_path_of(processes_per_node=8))
    if dist.get_rank() == 0:
        with open('links.json', 'w') as file:
            json.dump(calibration, file)

The engine's ranks read the file, and every rank plans with ``least_time`` on its
one-way speeds within a node and between nodes, telling nodes apart by host name. It
decides only which rank a block is read from when several hold it, as under ZeRO-1 and
ZeRO-2. Under ZeRO-3 each element has one holder, so the plan stays the same.

A trainer and a rollout that each run in their own torch world, as RL frameworks
run them, sync over a weight-update group that spans both, such as one built
with ``_new_process_group_helper``. Both worlds number their ranks from 0, so
pass ``ranks='group'``: ``replicas`` are then ranks of that group, and the
engine's storage maps are keyed by each trainer rank's rank in it. There the
trainer's world holds only the trainer, so its engine needs no ``mpu``.
Maintenance contact: ``@Achyuthan-S``.

Syncing into a rollout engine
-----------------------------

A ``HybridEngineRollout`` over the trainer's own engine reads its weights
directly. To generate in another layout, such as with AutoTP while the trainer
uses ZeRO alone, give the rollout an engine of its own over a copy of the model,
and the trainer as ``train_engine``::

    generation_engine = deepspeed.initialize(model=model_copy, config=generation_config)[0]
    rollout = build_rollout(rollout_config, generation_engine=generation_engine,
                            tokenizer=tokenizer, train_engine=trainer)

    rollout.sync_weights(step)  # after each optimizer step, on every rank

``sync_weights`` then copies the trainer's weights into the rollout's shards and
refreshes what the rollout derived from the old ones. Both layouts are read from
the engines. Where a rank holds only one of them, make the sync once on every rank,
with ``None`` for the engine or the rollout a rank does not have, and call it after
each step::

    sync = weight_sync(engine=trainer, rollout=rollout)
    sync()

The two models must have the same parameter names and dtype. Module buffers are
not copied. The copies are planned at the first call and prepared as for
``weight_sync``, and the trainer's ``affine_transfer`` config applies.
``Zero3Repartition``, described below, may move the trainer to other ranks between
two syncs: the next one plans for them, and coming back to earlier ranks reuses
their plan. Call ``rollout.weight_sync.release()`` on every rank before such a move
and before ``offload_states()``, so that the trainer's old shards are freed.
Maintenance contact: ``@Achyuthan-S``.

Changing a ZeRO-3 engine's data-parallel ranks
----------------------------------------------

An RL loop may train on all GPUs in one phase and on half of them in another,
while the other half generates. ``Zero3Repartition`` in
``deepspeed.runtime.rollout.zero3_repartition`` changes the ranks one ZeRO-3
engine is partitioned over, between optimizer steps, without a second engine
and without a checkpoint::

    from deepspeed.runtime.rollout.zero3_repartition import TrainerMPU, Zero3Repartition

    all_ranks, half = TrainerMPU([0, 1, 2, 3]), TrainerMPU([0, 1])  # on every rank
    engine, *_ = deepspeed.initialize(model=model, model_parameters=model.parameters(),
                                      config=config, mpu=all_ranks)
    to_half, to_all = Zero3Repartition(engine, half), Zero3Repartition(engine, all_ranks)

    ...  # train on four ranks
    to_half.execute()  # every rank; ranks 2 and 3 give their state back
    ...  # train on ranks 0 and 1, with twice the accumulation steps
    to_all.execute()   # ranks 2 and 3 receive their partitions again

The fp32 master partitions and the optimizer's moments move on the IR: both
layouts are ``zero_storage_affine_map`` storage maps, which follow from the
parameter sizes and the ranks alone, so every rank plans the move with
``plan_transfers`` without communication, and the move is one
``prepare_transfers`` batch. The new partitions are allocated and the batch is
agreed on before the engine changes, so a move that is refused raises on every
rank and leaves the engine as it was. An object keeps the plans it made, so
moving back to a layout reuses them. The engine keeps its tensor objects, so its
optimizer state, hooks and parameter coordinator stay valid; the low-precision
partitions are refreshed from the fp32 master, and the global batch is kept.

The scope is ZeRO-3 with every parameter trained, over data parallelism alone,
and only ranks that held the engine when it was built; offload, hpZ, MiCS, Muon,
ZenFlow, quantized weights or gradients and fp16 ``torch_autocast`` are refused.
So is a move between ``engine.offload_states`` and ``engine.reload_states``:
reload first; the next ``offload_states`` makes host copies of the new sizes.
Module buffers and the data loader's sampler are left to the caller. A rank that
left must not use its engine until it comes back: its partitions have no memory
behind them, and its collectives would wait for the group it left.
Maintenance contact: ``@LiRunGuo``.
