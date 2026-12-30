# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import os
import subprocess
import time
import xml.etree.ElementTree as ET


def busy_devices(devices):
    # Query the full device list so a visibility filter cannot renumber the selected cards.
    env = os.environ.copy()
    env.pop('CUDA_VISIBLE_DEVICES', None)
    report = subprocess.check_output(['xpu-smi', '-q', '-x'], env=env, timeout=30)
    cards = {int(card.findtext('minor_number')): card for card in ET.fromstring(report).findall('xpu')}
    missing = devices - cards.keys()
    if missing:
        raise RuntimeError(f'xpu-smi did not report XPU IDs {sorted(missing)}')

    busy = []
    for device in sorted(devices):
        card = cards[device]
        processes = card.find('processes')
        # Require positive evidence of idle cards; missing or unknown readings are not idle.
        if (card.findtext('fb_memory_usage/used') != '0 MiB' or card.findtext('utilization/xpu_util') != '0 %'
                or processes is None or len(processes) or (processes.text or '').strip()):
            busy.append(device)
    return busy


def main():
    devices = {int(device) for device in os.environ['CUDA_VISIBLE_DEVICES'].split(',')}
    deadline = time.monotonic() + 120 * 60
    idle_samples = 0
    while time.monotonic() < deadline:
        busy = busy_devices(devices)
        idle_samples = 0 if busy else idle_samples + 1
        print(f'Checking XPUs {sorted(devices)}: busy {busy}, consecutive idle samples {idle_samples}/3', flush=True)
        if idle_samples == 3:
            return
        time.sleep(max(0, min(60, deadline - time.monotonic())))
    raise SystemExit('::error::Timed out after 120 minutes waiting for idle XPUs')


if __name__ == '__main__':
    main()
