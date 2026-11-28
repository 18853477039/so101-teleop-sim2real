```bash
    lerobot_eval \
    --task Lerobot-So101-Teleop-Centrifuge-Vials-Tray-To-Tray \
    --policy_path nvkartik/smolvla-so101_teleop_vials_tray_to_tray_merged
```


```bash
    lerobot_eval \
    --task Lerobot-So101-Teleop-Centrifuge-Vials-Tray-To-Tray \
    --policy_path sreetz-nv/gr00t-so101_teleop_vials_tray_to_tray_merged
```


```bash
   lerobot_eval \
    --task Lerobot-So101-Teleop-Centrifuge-Vials-Tray-Eval \
    --policy_path sreetz-nv/gr00t-so101_teleop_vials_tray_merged
```

```bash
   lerobot_eval \
    --task Lerobot-So101-Teleop-Centrifuge-Vials \
    --policy_path sreetz-nv/gr00t-so101_teleop_vials_merged
```

```bash
   lerobot_eval \
    --task Lerobot-So101-Teleop-Centrifuge-Vials-Tray \
    --policy_path nvkartik/pi05-so101_teleop_vials_alt
```


for gr00t, we need a speperate env, it cant co-exist with pi or smolVLA

```bash
uv pip install ninja "packaging>=24.2,<26.0" # flash attention dependencies
uv pip install "flash-attn>=2.5.9,<3.0.0" --no-build-isolation
uv pip uninstall transformers
uv pip install "transformers>=4.53.0,<5.0.0" "peft>=0.13.0,<1.0.0" "dm-tree>=0.1.8,<1.0.0" "timm>=1.0.0,<1.1.0" "Pillow>=10.0.0,<13.0.0" "decord>=0.6.0,<1.0.0"
```