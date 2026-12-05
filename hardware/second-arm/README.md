# Second AM-ARM200 arm: parts

Spec section 2: one arm is built; Connor builds the second in the hardware phase from the same upstream kit, stock
(links, servos, wiring, controller board and base unchanged), with the cloth gripper of decision 031 in place of the
stock jaws. Decision 002 models it as an identical build (a renamed copy, not a mirror). The build steps are in
[docs/hardware/01-build.md](../../docs/hardware/01-build.md); the shopping list is
[docs/hardware/shopping-list.md](../../docs/hardware/shopping-list.md). Nothing is bought: Connor approves first, and
whether he already has any of these parts is UNVERIFIED.

`bom.csv` is the follower arm of upstream's bill of materials, `am-arm200/bom.md` at AM-ARM commit
`5b03af1ef6c80595bd988e0137cf8e7c35811eb6` (the commit decision 002 and `models/servos.json` cite), read on 2026-12-05
through the GitHub contents API (sha256 of the file read: `022fd05004607708a43fa9424a9b1d8e0cc3d905a81219dde94d909a57310133`).
The leader arm (a teleoperation arm with 5 V servos) is left out: Simulo drives the arms, so no leader is needed. The
optional USB wrist camera and its M2 × 12 screws are left out: decision 031's arm model has no wrist camera (the ZED Mini
is on a fixed platform, decision 008).

Prices, by `price_source`:

- **vendor page**: the 12 V STS3215 at DFRobot (SKU SER0070, `https://www.dfrobot.com/product-2962.html`, USD 19.90,
  fetched 2026-12-05; the page shows no stock line). The same page is cited by spec section 7 and decision 033 for the
  servo's torque and encoder; no earlier record took its price.
- **upstream bom.md (listed cost)**: the cost upstream lists for its US link. It is the upstream author's figure, not a
  vendor page fetched here, so each such row's vendor price is UNVERIFIED and its `fetched` cell reads
  `bom.md read 2026-12-05` (the date upstream's listing was read, not a vendor page's). The Alibaba, AliExpress and
  Amazon pages were not fetched; Waveshare's page refused the fetch (HTTP 403); the STS3095 sellers tried
  (openelab.com, HTTP 429; rcdrone.top, HTTP 403) refused too.
- **UNVERIFIED**: upstream gives no US price for the M3 × 10 screws and the heat-set inserts.

`upstream-tree-5b03af1.txt` lists upstream's files at that commit (read 2026-12-05 through the GitHub trees API); the
kit's test checks every `AM-ARM:` path and follower STL name the kit's pages give against it, offline.

`upstream_usd` and `upstream_cny` keep upstream's listed unit costs for every row. Upstream's follower total, $243.33,
is the sum of the US column over the required rows (`tests/test_hardware_kit.py` checks it).

Robot-sim documents the arm's servos and wiring, not its parts or prices: the starter profile
`public/models/am-arm200/profile.json` (servo IDs 1-7, STS3095 for IDs 1-3, STS3215 for 4-7, 1 Mbaud), the bridge's
README (power-supply headroom, bus capacitance, gain flags) and `packages/robot-sim-bridge/bridge/HARDWARE-NOTES.md`
(the built arm's signs, gains and bring-up log), all read at `feat/bimanual-fold` `de51b86`.
