# hardware

- `gripper/` — cloth gripper (Phase C): build123d sources, STEP/STL, renders, BOM, assembly, URDF updates.
- `camera-platform/` — fixed ZED Mini stand (Phase C, [decision 032](../docs/decisions/032-camera-platform.md)): build123d sources, STEP/STL, renders, BOM at fetched prices (awaiting Connor's approval), assembly, print settings and hardware-phase checks.
- `sensors/` — grasp-check sensor candidates (Phase C): what each reports, the USB path to the Mac, cloth evidence and the cost table for both grippers at fetched prices ([decision 033](../docs/decisions/033-gripper-sensor-candidates-and-protocol.md), Proposed; nothing recommended yet).
- `second-arm/` — the second AM-ARM200's parts: upstream AM-ARM's follower BOM with each price's source, and `upstream-tree-5b03af1.txt`, upstream's file list at the commit the kit cites (build notes in [docs/hardware/01-build.md](../docs/hardware/01-build.md)).
- `shopping_list.py` — generates the consolidated [shopping list](../docs/hardware/shopping-list.md) of the hardware kit (spec 11) from the four BOMs above.
- `template/` — the 1:1 paper template that places the two arm bases and the shirt (spec 2 and 5.4), generated from `models/rig/placement.json`; printing instructions in its README.

Every bought part goes in a BOM with a fetched price and source link. Connor approves before anything is bought; the agent never buys.
