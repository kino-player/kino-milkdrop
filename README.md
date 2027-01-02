# kino-milkdrop

A pure-Crystal MilkDrop (`.milk`) audio visualizer shard for **Kino** and **Garnet**, transforming any `Kino::Audio::Decoder` (or `IO`) into a live `Garnet::Graphics::StreamingTexture` / `Garnet::Graphics::Material`.

## Features

- **`.milk` Preset Engine**: Parses Winamp MilkDrop / projectM `.milk` files from any `IO`, file, or directory, supporting scalar parameters, `per_frame_init`, `per_frame`, and `per_pixel` (32×24 warp mesh) equations, 4 custom waves, 4 custom shapes, borders, video echo, built-in waveform modes, `warp_`/`comp_` HLSL shaders (transpiled to GLSL 330 & Metal MSL on the GPU with `CanvasShaderPass`, 3-level GPU blur pyramid atlas, and procedural 2D/3D noise textures, plus a pure-Crystal CPU fallback), and both CPU and GPU rendering.
- **EEL2 Bytecode VM**: Compiles Nullsoft EEL2 equations (`sin`, `cos`, `atan2`, `pow`, `if`, `above`, `below`, `q1`–`q32`, `t1`–`t8`, `bass`, `mid`, `treb`, etc.) to flat stack bytecode for allocation-free per-frame and per-vertex execution.
- **Built-in Online Preset Repository (`Milkdrop::Repository`)**: Lists and downloads `.milk` presets directly from public GitHub packs (such as `projectM-visualizer/presets-cream-of-the-crop`, `presets-milkdrop-original`, and `presets-projectm-classic`) with optional local disk caching.
- **6 Built-in `.milk` Presets**: Works out of the box with no external files required.

## Usage

```crystal
require "kino-milkdrop"

# 1. Stream any Kino audio source into a Garnet texture
File.open("song.mp3", "rb") do |io|
  sv = Milkdrop::StreamVisualizer.open(io, width: 640, height: 360)

  # Load a local .milk preset or stream one from any IO
  sv.load_file("presets/my_preset.milk")

  # Or pull directly from GitHub's Cream of the Crop pack (~10,000 presets)
  repo = Milkdrop::Repository.new(cache_dir: File.expand_path("~/.cache/milkdrop"))
  repo.fetch_random(Milkdrop::Repository::CREAM_OF_THE_CROP, count: 5).each do |preset|
    sv.load_preset(preset)
  end

  # Each frame:
  pcm = sv.advance(dt)
  # Draw `sv.material` on a Garnet quad!
end
```
