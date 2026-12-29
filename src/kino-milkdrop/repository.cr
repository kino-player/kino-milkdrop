require "http/client"
require "json"
require "uri"
require "file_utils"
require "./preset"

module Milkdrop
  # Identifies a GitHub repository hosting `.milk` preset files.
  record RepoSpec,
    owner : String,
    repo : String,
    branch : String = "master" do
    def tree_api_url : String
      "https://api.github.com/repos/#{@owner}/#{@repo}/git/trees/#{@branch}?recursive=1"
    end

    def raw_url(relative_path : String) : String
      encoded = relative_path.split('/').map { |seg| URI.encode_path_segment(seg) }.join('/')
      "https://raw.githubusercontent.com/#{@owner}/#{@repo}/#{@branch}/#{encoded}"
    end
  end

  # A remote `.milk` preset discovered in a repository.
  record PresetEntry,
    name : String,
    path : String,
    download_url : String

  # Lists and pulls `.milk` presets from public GitHub preset packs (such as
  # `projectM-visualizer/presets-cream-of-the-crop`), with optional local disk caching.
  class Repository
    CREAM_OF_THE_CROP = RepoSpec.new("projectM-visualizer", "presets-cream-of-the-crop", "master")
    MILKDROP_ORIGINAL = RepoSpec.new("projectM-visualizer", "presets-milkdrop-original", "master")
    PROJECTM_CLASSIC  = RepoSpec.new("projectM-visualizer", "presets-projectm-classic", "master")

    USER_AGENT = "crystal-milkdrop/#{VERSION}"

    getter cache_dir : String?
    @tree_cache = {} of String => Array(PresetEntry)
    @http_get : (String -> String)?

    def initialize(@cache_dir : String? = nil, @http_get : (String -> String)? = nil)
      if dir = @cache_dir
        FileUtils.mkdir_p(dir)
      end
    end

    # Parses a GitHub Git Trees JSON payload into `PresetEntry` items.
    def self.parse_tree_json(
      json : String,
      repo : RepoSpec,
      *,
      filter : String? = nil,
      limit : Int32? = nil,
    ) : Array(PresetEntry)
      parsed = JSON.parse(json)
      tree = parsed["tree"]?.try(&.as_a?)
      return [] of PresetEntry unless tree

      needle = filter.try(&.downcase)
      entries = [] of PresetEntry
      tree.each do |node|
        next unless node["type"]?.try(&.as_s?) == "blob"
        path = node["path"]?.try(&.as_s?)
        next unless path && path.downcase.ends_with?(".milk")

        name = File.basename(path, File.extname(path))
        if needle && !name.downcase.includes?(needle) && !path.downcase.includes?(needle)
          next
        end

        entries << PresetEntry.new(name: name, path: path, download_url: repo.raw_url(path))
        break if limit && entries.size >= limit
      end
      entries
    end

    # Lists all `.milk` presets in *repo* using GitHub's recursive tree API.
    # Caches the JSON index both in memory and on disk (when `cache_dir` is set).
    def list_presets(
      repo : RepoSpec = CREAM_OF_THE_CROP,
      *,
      filter : String? = nil,
      limit : Int32? = nil,
      refresh : Bool = false,
    ) : Array(PresetEntry)
      cache_key = "#{repo.owner}/#{repo.repo}@#{repo.branch}"
      all = if !refresh && (cached = @tree_cache[cache_key]?)
              cached
            else
              json = fetch_tree_json(repo, refresh: refresh)
              parsed = self.class.parse_tree_json(json, repo)
              @tree_cache[cache_key] = parsed
              parsed
            end

      result = if needle = filter.try(&.downcase)
                 all.select { |e| e.name.downcase.includes?(needle) || e.path.downcase.includes?(needle) }
               else
                 all
               end
      limit ? result.first(limit) : result
    end

    # Downloads (or reads from cache) a single `PresetEntry` and parses it via `Preset.from_io`.
    def fetch_preset(entry : PresetEntry) : Preset
      if cache_path = cached_file_path(entry.path)
        if File.exists?(cache_path)
          return Preset.from_file(cache_path)
        end
        body = http_get_string(entry.download_url)
        FileUtils.mkdir_p(File.dirname(cache_path))
        File.write(cache_path, body)
        return Preset.parse(body, name: entry.name, path: cache_path)
      end

      fetch_by_url(entry.download_url, name: entry.name)
    end

    # Streams any raw `.milk` URL directly into `Preset.from_io`.
    def fetch_by_url(url : String, *, name : String? = nil) : Preset
      resolved_name = name || begin
        uri = URI.parse(url)
        base = URI.decode_www_form(File.basename(uri.path))
        File.basename(base, File.extname(base))
      end

      headers = HTTP::Headers{"User-Agent" => USER_AGENT}
      HTTP::Client.get(url, headers: headers) do |response|
        unless response.success?
          raise IO::Error.new("Failed to fetch preset #{url}: HTTP #{response.status_code}")
        end
        return Preset.from_io(response.body_io, name: resolved_name)
      end
    end

    # Fetches a single random preset from *repo* (reusing the cached tree index).
    def random_preset(
      repo : RepoSpec = CREAM_OF_THE_CROP,
      *,
      filter : String? = nil,
      rng : Random = Random.new,
    ) : Preset?
      entries = list_presets(repo, filter: filter)
      return nil if entries.empty?
      fetch_preset(entries.sample(rng))
    end

    # Returns a lazy `Iterator(Preset)` over all presets in *repo*.
    # Fetches the tree listing on first `#next` and downloads/parses each
    # `.milk` file one at a time on demand.
    def each_preset(
      repo : RepoSpec = CREAM_OF_THE_CROP,
      *,
      shuffle : Bool = false,
      loop : Bool = false,
      filter : String? = nil,
      rng : Random = Random.new,
    ) : PresetIterator
      PresetIterator.new(self, repo, shuffle: shuffle, loop: loop, filter: filter, rng: rng)
    end

    # Convenience helper: lists *repo*, samples *count* random presets, and fetches them.
    def fetch_random(
      repo : RepoSpec = CREAM_OF_THE_CROP,
      *,
      count : Int32 = 1,
      filter : String? = nil,
      rng : Random = Random.new,
    ) : Array(Preset)
      entries = list_presets(repo, filter: filter)
      return [] of Preset if entries.empty?

      picked = entries.sample({count, entries.size}.min, rng)
      presets = [] of Preset
      picked.each do |entry|
        begin
          presets << fetch_preset(entry)
        rescue
          # Skip transient download errors for individual files
        end
      end
      presets
    end

    private def fetch_tree_json(repo : RepoSpec, *, refresh : Bool) : String
      if dir = @cache_dir
        idx_path = File.join(dir, "#{repo.owner}_#{repo.repo}_#{repo.branch}_tree.json")
        if !refresh && File.exists?(idx_path)
          return File.read(idx_path)
        end
        json = http_get_string(repo.tree_api_url)
        File.write(idx_path, json)
        return json
      end
      http_get_string(repo.tree_api_url)
    end

    private def cached_file_path(relative_path : String) : String?
      dir = @cache_dir
      return nil unless dir
      # Sanitize path segments to prevent directory traversal
      safe = relative_path.split('/').reject { |s| s.empty? || s == "." || s == ".." }.join('/')
      File.join(dir, "presets", safe)
    end

    private def http_get_string(url : String) : String
      if custom = @http_get
        return custom.call(url)
      end
      headers = HTTP::Headers{"User-Agent" => USER_AGENT, "Accept" => "application/vnd.github+json"}
      response = HTTP::Client.get(url, headers: headers)
      unless response.success?
        raise IO::Error.new("HTTP #{response.status_code} fetching #{url}")
      end
      response.body
    end
  end

  # Lazy `Iterator(Preset)` streaming `.milk` presets one at a time from a
  # `Milkdrop::Repository` (optionally shuffled and/or infinitely looping).
  class PresetIterator
    include Iterator(Preset)

    @entries : Array(PresetEntry)? = nil
    @index : Int32 = 0

    def initialize(
      @repository : Repository,
      @repo : RepoSpec = Repository::CREAM_OF_THE_CROP,
      *,
      @shuffle : Bool = false,
      @loop : Bool = false,
      @filter : String? = nil,
      @rng : Random = Random.new,
      @entries : Array(PresetEntry)? = nil,
      @fetcher : (PresetEntry -> Preset)? = nil,
    )
      if list = @entries
        @entries = list.dup
        @entries.not_nil!.shuffle!(@rng) if @shuffle && list.size > 1
      end
    end

    def next : Preset | Stop
      entries = @entries ||= begin
        list = @repository.list_presets(@repo, filter: @filter).dup
        list.shuffle!(@rng) if @shuffle && list.size > 1
        list
      end
      return stop if entries.empty?

      attempts = 0
      while attempts < entries.size
        if @index >= entries.size
          return stop unless @loop
          @index = 0
          entries.shuffle!(@rng) if @shuffle && entries.size > 1
        end

        entry = entries[@index]
        @index += 1
        attempts += 1

        begin
          if fetcher = @fetcher
            return fetcher.call(entry)
          else
            return @repository.fetch_preset(entry)
          end
        rescue
          # Skip any individual preset that fails to fetch or parse
        end
      end

      stop
    end
  end
end
