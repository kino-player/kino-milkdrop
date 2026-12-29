require "kino"
require "./visualizer"

module Milkdrop
  # High-level adapter transforming any `Kino::Audio::Decoder` (or raw `IO`)
  # directly into a live Garnet `Graphics::StreamingTexture` / `Graphics::Material`.
  class StreamVisualizer
    getter decoder : Kino::Audio::Decoder
    getter analyzer : AudioAnalyzer
    getter visualizer : Visualizer
    getter? eof : Bool = false

    @pcm_buf : Slice(Float32)

    def initialize(
      @decoder : Kino::Audio::Decoder,
      *,
      width : Int32 = 480,
      height : Int32 = 270,
      presets : Array(Preset)? = nil,
      preset : Preset? = nil,
      auto_cycle : Bool = true,
    )
      @analyzer = AudioAnalyzer.new
      @visualizer = Visualizer.new(width, height, presets: presets, preset: preset, auto_cycle: auto_cycle)
      @pcm_buf = Slice(Float32).new(4096 * @decoder.channels)
    end

    def self.open(
      io : IO,
      *,
      sample_rate : Int32 = 48_000,
      width : Int32 = 480,
      height : Int32 = 270,
      presets : Array(Preset)? = nil,
      preset : Preset? = nil,
      auto_cycle : Bool = true,
    ) : self
      dec = Kino::Audio::Decoder.new(io, sample_rate: sample_rate, channels: 2)
      new(dec, width: width, height: height, presets: presets, preset: preset, auto_cycle: auto_cycle)
    end

    def texture : Garnet::Graphics::Texture
      @visualizer.texture
    end

    def region : Garnet::Graphics::TextureRegion
      @visualizer.region
    end

    def material : Garnet::Graphics::Material
      @visualizer.material
    end

    def streaming_texture : Garnet::Graphics::StreamingTexture
      @visualizer.streaming_texture
    end

    def current_preset : Preset
      @visualizer.current_preset
    end

    def load_preset(preset : Preset, *, replace : Bool = false) : Preset
      @visualizer.load_preset(preset, replace: replace)
    end

    def load_io(io : IO, *, name : String = "Stream Preset", replace : Bool = false) : Preset
      @visualizer.load_io(io, name: name, replace: replace)
    end

    def load_file(path : String, *, replace : Bool = false) : Preset
      @visualizer.load_file(path, replace: replace)
    end

    def next_preset : Preset
      @visualizer.next_preset
    end

    def prev_preset : Preset
      @visualizer.prev_preset
    end

    # Advances the audio stream by *dt* seconds, feeds the FFT analyzer, and
    # updates the Garnet `StreamingTexture`. Returns the decoded PCM slice
    # (empty at EOF) so callers can optionally play it through `Garnet::Audio`.
    def advance(dt : Float64) : Slice(Float32)
      want_frames = {(dt * @decoder.sample_rate).round.to_i, 1}.max
      need_samples = want_frames * @decoder.channels
      @pcm_buf = Slice(Float32).new(need_samples) if @pcm_buf.size < need_samples

      slice = @pcm_buf[0, need_samples]
      got = @eof ? 0 : @decoder.read(slice)
      if got == 0
        @eof = true
      elsif @decoder.channels == 2
        @analyzer.push_stereo(slice, got)
      else
        @analyzer.push_mono(slice, got)
      end

      @analyzer.analyze(dt)
      @visualizer.update(dt, @analyzer)
      slice[0, got * @decoder.channels]
    end
  end
end
