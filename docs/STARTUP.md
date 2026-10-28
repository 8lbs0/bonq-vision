# Startup procedure (manual operation)

The vision service does **not** start at boot (see the end for how to change that).
Prototype setup: Pi 5 + USB webcam, laptop on the same network.

## 1. Power up

- Use the 5 V / 5 A USB-C supply. **Not** a laptop port: the Pi 5 limits USB current and can brown out.
- Plug the USB camera in before boot (or at least before starting the vision).
- Wait ~30 s. The Pi joins the configured Wi-Fi on its own.

## 2. Connect

```
ssh lb@bonq.local
```

If `bonq.local` doesn't resolve: `ssh lb@192.168.0.184` (home LAN; check the router on other networks).

## 3. Pre-checks

```
bonq-vision probe          # camera listed? (USB webcam = /dev/video0)
vcgencmd measure_temp      # well under 80 °C before starting
vcgencmd get_throttled     # 0x0 = clean since boot
```

## 4. Start the vision (pick one)

Foreground, Ctrl-C to stop:

```
cd ~/bonq-vision
bonq-vision run -m red --show-mask --log data/detections.jsonl
```

Or as a background service (survives closing SSH):

```
sudo systemctl start bonq-vision
journalctl -u bonq-vision -f      # live log; Ctrl-C only stops watching
```

## 5. Watch

Browser: **http://bonq.local:8080** - live video with boxes, colour mask top-right, fps and
detections (JSON) underneath. `red_candidate` = small red blob, too far to judge shape;
`red_circle` = confirmed target.

## 6. Record (optional)

```
bonq-vision run -m red --record data/test1.mp4     # annotated video
bonq-vision capture --every 0.5 -o data/raw        # stills, e.g. for labelling
```

Only one program can hold the camera: stop the service first (`sudo systemctl stop bonq-vision`)
before `capture` / `snap` / `record`.

Copy files to the laptop (run on the laptop):

```
scp lb@bonq.local:~/bonq-vision/data/test1.mp4 .
```

## 7. Stop and shut down

```
sudo systemctl stop bonq-vision    # if started as a service (Ctrl-C otherwise)
sudo poweroff
```

Wait until the green LED stops blinking (~5 s) before pulling power - yanking it while running
can corrupt the SD card.

## Notes

- **Start at boot:** `sudo systemctl enable bonq-vision` (edit `ExecStart` in
  `/etc/systemd/system/bonq-vision.service` to change camera/model/flags).
- **CSI camera** (Camera Module 3 Wide, once the 22-to-15 pin cable arrives): add
  `-s csi --hfov 102`, which also enables `range_m` / `bearing_deg` in the output.
- **Heat:** without the Active Cooler, run the red detector, not YOLO - YOLO live passed 85 °C
  and throttled. `vcgencmd get_throttled` != `0x0` means it has throttled since boot.
- **Update code:** push to GitHub from the laptop, then on the Pi `cd ~/bonq-vision && git pull`
  (once the Pi has GitHub access), or `git push pi main` from the laptop with an SSH remote.
