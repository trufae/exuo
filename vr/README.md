# EXUO Neural Atlas

Explore the [Qwen4 routing trace](../doc/graph.md) in a Meta Quest browser or on a flat screen. The build reads the embedded observations in `doc/expert-graph-3d.html`. It includes the trace, Three.js and fonts in one offline page. No model server or CDN is needed.

![Galaxy view of all 10,240 routed experts](preview.png)

## Watch the whole network

The atlas opens in **Galaxy** with all 40 layers. Layer 0 starts at the bottom and layer 39 at the top. Each layer holds 256 experts. The seven colored groups twist up through the stack, grouped by sample preference. Selecting a layer opens space around it. Gray points never appeared in the trace.

In VR, pinch **Watch galaxy** above the network to enlarge it, hide the panels and start a slow rotation that tilts to show different angles. Look down to pause, resume or show the panels. Grabbing the galaxy also pauses the rotation. Select an expert, then toggle **Galaxy** on the left to inspect its layer in the stack. On desktop press **G** to switch views. Your selected expert, sample and token carry over.

## Start

From the repository root, use Make, Node.js 22.16+, npm and OpenSSL.

```sh
cd vr
make
```

`make` installs the locked dependencies on first use and after changes to either npm manifest. It then builds the page and starts HTTPS on `0.0.0.0:5173`. With dependencies already installed, `npm start` and `npm run dev:vr` start the same server.

### Quest over Wi-Fi

Open the printed HTTPS address for your Wi-Fi interface in Quest Browser, accept the self-signed certificate warning, enable hand tracking and choose **Enter VR**. Look ahead while entering to place the atlas at your height. On the host, open <https://localhost:5173/>.

Anyone who can reach the port can read the bundled trace, including decoded tokens. The server serves only the built page. Restart after a Wi-Fi address change to update the certificate.

### Quest over USB

1. Enable developer mode on the Quest, connect USB and accept the headset's debugging prompt.
2. Run `make usb` instead of `make` for HTTP on loopback only. Run `adb reverse tcp:5173 tcp:5173` in another terminal.
3. Open <http://localhost:5173/> in Quest Browser and choose **Enter VR**.

For an offline desktop copy, run `npm run build` from `vr/` after installing dependencies and open `dist/index.html` directly.

## Navigate

| Gesture | Result |
| --- | --- |
| Point with either hand, pinch and release | Select an expert, bright link, token or panel button |
| Pinch away from a panel and lift or lower your hand about 8 cm | Step up or down one layer. Keep moving to step farther |
| Pinch and sweep sideways | Turn the network left or right |
| Pinch and pull toward you or push away | Tip the network forward or back. Release and regrip to keep turning through 360° |
| Reach within 3 cm of an expert and pinch | Pull the expert out of the cluster. Its lines follow your hand |
| Pinch both hands | Move together to pan, spread or close to zoom |
| Hold both pinches and raise one hand | Roll the stack like a steering wheel |
| Hold both pinches and turn both wrists forward | Tilt the stack around the line between your hands |
| Select a number above the stack | Jump to that layer |
| Select **Recenter** | Restore the stack, panels and any moved experts in front of you |

Quest controllers use the pointing ray and either trigger or grip for the same gestures. Flick a thumbstick vertically to step layers. The left panel controls samples and visibility. The right panel follows peers, returns to the previous expert and finds matching tokens. The lower panel selects tokens and lists all eight routed experts at the current layer.

On desktop, click to inspect, drag to orbit, scroll to zoom, Shift-drag to pan and Alt-drag to move an expert. Use ↑ and ↓ for layers, ← and → for tokens, Space to play and R to reset. Touchscreens support one-finger orbit and two-finger pan and zoom.

## Read the data

- In the stack, each disc is a layer. The center disc is in focus, with up to two neighbors on either side. **Single layer** isolates the focused disc. All 40 layers are reachable.
- Each of the 256 points per disc represents a routed expert. Color indicates the sample with its highest selection rate across the original trace. Size reflects use in the current filter. The inspector compares all seven samples and shows whether the expert survived the 224-expert trial.
- Choosing a sample filters the positions used for sizes and co-selection counts, dims unused experts and loads that sample's tokens. **All samples** pools counts and keeps the current token stream. Token positions are numbered from 1 within the filtered sample. Layers and expert IDs start at 0.
- Mint rings mark the eight experts chosen at the current token position in each layer. **Token path** connects each active expert to the nearest active expert on the next layer in Galaxy. In the stack it shows all 64 pairings between consecutive sets of eight. The large reticle marks the inspected expert, which may be outside the current route. Use **View tokens** or **Next matching token** to find positions that activated it.
- **Connections** highlights the selected expert’s top peers across the galaxy. In the stack it also draws a sparse overview. For each expert it picks a peer in the same and next layer by shared count divided by the square root of the product of their individual counts. Bright links show up to 14 visible peers of the inspected expert. The inspector ranks all peers, including distant layers, by shared count, breaking ties by phi correlation.
- The moving pulses illustrate co-selections at the same recorded token position. The animation timing is illustrative. Neither the layout nor the animated paths establish causal links. The trace has no individual neuron activations or weights.

## Verify

`npm test` checks the published counts, routes, graph edits and gesture behavior. `npm run test:browser` runs Playwright with installed Chrome and a simulated WebXR device adapted from r3's `scripts/xrmock.js`. Set `SHOTS` to a directory to save desktop, stereo and phone previews. The simulator cannot measure hand tracking quality or headset frame rate.
