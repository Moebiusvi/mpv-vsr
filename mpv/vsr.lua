-- NVIDIA RTX Video Super Resolution for mpv.
--
-- Keeps a VapourSynth filter in the video chain that upscales to exactly the
-- size at which the video is displayed, and updates it when that changes.

local options = require "mp.options"
local utils = require "mp.utils"
local msg = require "mp.msg"
local has_input, input = pcall(require, "mp.input")     -- mpv 0.38 or newer

local o = {
    enabled = true,
    mode = "standard",
    quality = "high",
    strength_standard = 1,
    strength_highbitrate = 1,
    strength_streaming = 0,
    denoise = "off",
    deblur = "off",
    min_scale = 1.1,
    hdr = false,
    device = 0,
    dir = "",
    key_toggle = "Ctrl+u",
    key_quality = "Alt+u",
    key_mode = "Ctrl+Alt+u",
    key_strength = "Alt+U",
    key_denoise = "Alt+d",
    key_deblur = "Alt+b",
    key_menu = "Alt+m",
}

-- What the menu saves as default, and the original values to reset them to.
local SAVED = {"enabled", "mode", "quality", "strength_standard", "strength_highbitrate",
               "strength_streaming", "denoise", "deblur"}
local ORIGINAL = {}
for _, name in ipairs(SAVED) do
    ORIGINAL[name] = o[name]
end

local QUALITIES = {"auto", "low", "medium", "high", "ultra"}
local MODES = {"standard", "highbitrate", "streaming", "bicubic"}
local LEVELS = {"off", "low", "medium", "high", "ultra"}    -- of denoise and deblur
-- Off, and all of NVIDIA's modes in the order of their numbers.
local MENU = {
    {"", "off"},
    {0, "bicubic"},
    {1, "standard", "low"}, {2, "standard", "medium"},
    {3, "standard", "high"}, {4, "standard", "ultra"},
    {8, "denoise", "low"}, {9, "denoise", "medium"},
    {10, "denoise", "high"}, {11, "denoise", "ultra"},
    {12, "deblur", "low"}, {13, "deblur", "medium"},
    {14, "deblur", "high"}, {15, "deblur", "ultra"},
    {16, "highbitrate", "low"}, {17, "highbitrate", "medium"},
    {18, "highbitrate", "high"}, {19, "highbitrate", "ultra"},
    {21, "streaming", "medium"}, {23, "streaming", "ultra"},
}
local NVIDIA_NAMES = {standard = "VSR", highbitrate = "HighBitrate", streaming = "Streaming"}
local STRENGTHS = {0, 0.25, 0.5, 0.75, 1}
local MAX_SIZE = 8192       -- output width and height
local TOLERANCE = 4         -- ignore size changes up to this many pixels
local END_MARGIN = 2        -- seconds; see refresh_near_end()
local SETTLE_TIME = 0.25    -- wait for window resizing to finish

local applied               -- what the filter in the chain was made from
local failed                -- settings that did not work, to not retry them
local window_resize         -- user's auto-window-resize, while overridden
local show_result = false   -- report the next status on the OSD
local running              -- name of the upscaling mode in use, as auto hides the level
local change_note           -- what the user just changed, shown along with it
local status_timer, status_tries
local streaming_works       -- it has run on this GPU
local update

local function data_dir()
    if o.dir ~= "" then
        return mp.command_native({"expand-path", o.dir})
    end
    local base = os.getenv("XDG_DATA_HOME")
    if not base or base == "" then
        base = (os.getenv("HOME") or "") .. "/.local/share"
    end
    return base .. "/mpv-vsr"
end

local status_file = utils.join_path(os.getenv("XDG_RUNTIME_DIR") or "/tmp",
                                    "mpv-vsr-" .. utils.getpid())

local function even(x)
    return math.floor(x / 2 + 0.5) * 2
end

-- Returns the wanted filter settings, or nil and the reason for having none.
local function wanted()
    if not o.enabled then
        return nil, "off"
    end
    local track = mp.get_property_native("current-tracks/video")
    local p = mp.get_property_native("video-dec-params")
    local osd = mp.get_property_native("osd-dimensions")
    if not track or not p or not p.w or not osd or osd.w <= 0 or osd.h <= 0 then
        return nil
    end
    if track.image or track.albumart then
        return nil, "not a video"
    end
    if (p.gamma == "pq" or p.gamma == "hlg") and not o.hdr then
        return nil, "off for HDR video"
    end
    if p.colormatrix == "dolbyvision" or p.colormatrix == "ycgco" or p.colormatrix == "bt.2100-pq"
        or p.colormatrix == "bt.2100-hlg"
    then
        return nil, "unsupported color matrix " .. p.colormatrix
    end
    if mp.get_property("video-crop", "") ~= "" then
        return nil, "cannot be combined with video-crop"
    end

    local w, h, crop = p.w, p.h, nil
    if p["crop-w"] and (p["crop-w"] ~= w or p["crop-h"] ~= h) then
        -- Round the position down and the size up, as chroma needs even numbers.
        local x, y = p["crop-x"] or 0, p["crop-y"] or 0
        local x1, y1 = x + p["crop-w"], y + p["crop-h"]
        x, y = x - x % 2, y - y % 2
        w, h = math.min(x1 + x1 % 2, w) - x, math.min(y1 + y1 % 2, h) - y
        crop = {x, y, w, h}
    end

    -- Size of the area the video covers, which is cropped by the window if
    -- panscan or zoom is in use (the margins are negative then).
    local show_w, show_h = osd.w - osd.ml - osd.mr, osd.h - osd.mt - osd.mb
    if (p.rotate or 0) % 180 == 90 then
        show_w, show_h = show_h, show_w
    end
    -- Non-square pixels stay non-square, so one factor serves both directions.
    local scale = math.min(show_h / h, MAX_SIZE / w, MAX_SIZE / h)
    if scale < o.min_scale then
        return nil, "not needed at this size"
    end
    local out_w, out_h = even(w * scale), even(h * scale)
    local par = p.par or 0      -- 0 if the file does not say
    if (par == 0 or par == 1) and math.abs(show_w - out_w) <= TOLERANCE then
        out_w = even(show_w)    -- hit the window's pixels exactly
    end
    if applied and math.abs(applied.width - out_w) <= TOLERANCE
        and math.abs(applied.height - out_h) <= TOLERANCE
        and applied.in_w == p.w and applied.in_h == p.h
    then
        out_w, out_h = applied.width, applied.height
    end

    local fps = mp.get_property_number("container-fps", 0)
    return {
        in_w = p.w, in_h = p.h, crop = crop,
        width = math.max(out_w, w), height = math.max(out_h, h),
        -- VapourSynth needs even sizes for subsampled chroma.
        convert = p.w % 2 == 1 or p.h % 2 == 1,
        mode = o.mode, quality = o.quality, device = o.device,
        strength = o["strength_" .. o.mode] or 1, denoise = o.denoise, deblur = o.deblur,
        fps = fps * math.max(1, mp.get_property_number("speed", 1)),
    }
end

local function remove_filter()
    if applied then
        mp.commandv("vf", "remove", "@vsr")
        if applied.convert then
            mp.commandv("vf", "remove", "@vsr-convert")
        end
        applied = nil
    end
    if status_timer then
        status_timer:kill()
        status_timer = nil
    end
end

-- When a filter is replaced, mpv loses what is queued inside. If that includes
-- the end of the file, playback hangs there. Seeking in place sends it again.
local function refresh_near_end()
    local left = mp.get_property_number("time-remaining")
    if left and left < END_MARGIN * math.max(1, mp.get_property_number("speed", 1)) then
        mp.commandv("seek", "0", "relative", "exact")
    end
end

local function quote(s)
    return "%" .. #s .. "%" .. s
end

local function percent(strength)
    return ("%d%%"):format(strength * 100 + 0.5)
end

local function capital(s)
    return s:sub(1, 1):upper() .. s:sub(2)
end

local function mode_name(mode, level)
    if mode == "bicubic" then
        return "VSR_Bicubic"
    elseif mode == "streaming" then     -- only exists as these two
        level = (level == "low" or level == "medium") and "medium" or "ultra"
    end
    return NVIDIA_NAMES[mode] .. "_" .. capital(level)
end

local function osd(text)
    mp.osd_message("RTX VSR: " .. text, 3)
end

-- Answers a key press. Does nothing if the change did not come from one.
local function report(text)
    if show_result then
        osd(change_note and change_note .. "\n" .. text or text)
        show_result = false
    end
end

-- The plugin reports through a file, since VapourSynth filters cannot talk to
-- scripts. mpv itself drops a filter that fails and continues without it.
local function check_status()
    local f = io.open(status_file)
    local line = f and f:read("*l")
    if f then
        f:close()
    end
    status_tries = status_tries - 1
    if not line and status_tries > 0 then
        return
    end
    status_timer:kill()
    status_timer = nil
    if not line then
        return
    end
    os.remove(status_file)

    local err = line:match("^error (.*)")
    if err and applied.mode == "streaming" and not streaming_works then
        -- Most likely an RTX 20 series card, which does not have this mode.
        msg.warn("streaming mode failed, using standard: " .. err)
        o.mode = "standard"
        remove_filter()
        update()
        return
    end
    if err then
        msg.error(err)
        failed = applied
        remove_filter()
        osd("failed, see the log\n" .. err)
        return
    end
    local from, to, mode, level = line:match("^ok (%S+) (%S+) (%S+) (%S+)")
    if not from then
        return
    end
    running = mode_name(mode, level)
    local text = ("%s → %s, %s"):format(from, to, running)
    if mode ~= "bicubic" then
        text = text .. ", strength " .. percent(applied.strength)
    end
    for _, pass in ipairs({"denoise", "deblur"}) do
        if applied[pass] ~= "off" then
            text = ("%s, %s_%s"):format(text, capital(pass), capital(applied[pass]))
        end
    end
    streaming_works = streaming_works or applied.mode == "streaming"
    msg.info(text)
    report(text)
end

local function same(a, b)
    return a and b and utils.format_json(a) == utils.format_json(b)
end

local function add_filter(want)
    local dir = data_dir()
    local script = dir .. "/vsr.vpy"
    if not utils.file_info(script) or not utils.file_info(dir .. "/libmpv-vsr.so") then
        msg.error("not installed in " .. dir .. "; run install.sh")
        failed = want
        return
    end

    if window_resize == nil then
        -- The filter changes the video size, which would resize the window.
        window_resize = mp.get_property_native("auto-window-resize")
        mp.set_property_native("auto-window-resize", false)
    end

    os.remove(status_file)
    local args = utils.format_json({
        dir = dir, status_file = status_file, crop = want.crop,
        width = want.width, height = want.height, mode = want.mode, quality = want.quality,
        strength = want.strength, denoise = want.denoise, deblur = want.deblur,
        fps = want.fps, device = want.device,
        -- A paused frame would not be redrawn once the model is ready.
        wait = mp.get_property_native("pause"),
    })
    if applied and applied.convert and not want.convert then
        mp.commandv("vf", "remove", "@vsr-convert")
    end
    if want.convert and not (applied and applied.convert) then
        mp.commandv("vf", "pre", "@vsr-convert:format=fmt=yuv444p10")
    end
    -- Adding a filter whose label exists replaces it in place. Few concurrent
    -- frames are enough to keep the GPU busy; more only add latency.
    local ok = mp.commandv("vf", "add", "@vsr:vapoursynth=file=" .. quote(script) ..
                           ":buffered-frames=2:concurrent-frames=3:user-data=" .. quote(args))
    applied = want
    if not ok then
        msg.error("mpv could not create the filter")
        failed = want
        remove_filter()
        return
    end
    if status_timer then
        status_timer:kill()
    end
    refresh_near_end()
    status_tries = 100
    status_timer = mp.add_periodic_timer(0.1, check_status)
end

function update()
    local want, reason = wanted()
    if want and same(want, failed) then
        return
    end
    if not want then
        if applied and reason then
            remove_filter()
            refresh_near_end()
        end
        if reason then
            report(reason)
        end
    elseif not same(want, applied) then
        add_filter(want)
    end
end

local update_timer = mp.add_timeout(SETTLE_TIME, update, true)
local function schedule_update()
    update_timer:kill()
    update_timer:resume()
end

local function user_update(note)
    if note then
        osd(note)
    end
    failed = nil
    show_result = true
    change_note = note
    update()
end

local function cycle(list, value)
    for i, v in ipairs(list) do
        if v == value then
            return list[i % #list + 1]
        end
    end
    return list[1]
end

local function toggle()
    o.enabled = not o.enabled
    user_update()
end

local function cycle_quality()
    o.quality = cycle(QUALITIES, o.quality)
    user_update("quality " .. o.quality)
end

local function cycle_mode()
    o.mode = cycle(MODES, o.mode)
    user_update("mode " .. o.mode)
end

-- Every mode has its own strength, as the best value differs a lot.
local function cycle_strength()
    if o.mode == "bicubic" then
        osd("bicubic has no strength")
        return
    end
    local name = "strength_" .. o.mode
    local new = STRENGTHS[1]
    for _, v in ipairs(STRENGTHS) do
        if v > o[name] + 0.001 then
            new = v
            break
        end
    end
    o[name] = new
    user_update(("%s strength %s"):format(o.mode, percent(new)))
end

local function cycle_pass(name)
    o[name] = cycle(LEVELS, o[name])
    user_update(name .. " " .. o[name])
end

-- Writes the settings to vsr.conf, or comments them out again. All other lines stay.
local function write_config(reset)
    local path = mp.find_config_file("script-opts/vsr.conf")
        or mp.command_native({"expand-path", "~~home/script-opts/vsr.conf"})
    local lines = {}
    local f = io.open(path)
    if f then
        for line in f:lines() do
            lines[#lines + 1] = line
        end
        f:close()
    end
    for _, name in ipairs(SAVED) do
        local value = o[name]
        if type(value) == "boolean" then
            value = value and "yes" or "no"
        elseif type(value) == "number" then
            value = ("%g"):format(value)
        end
        local new = (reset and "#" or "") .. name .. "=" .. value
        local active, commented
        for i, line in ipairs(lines) do
            if line:match("^%s*" .. name .. "%s*=") then
                lines[i] = new
                active = true
            elseif line:match("^#" .. name .. "=") then
                commented = i
            end
        end
        if not active and commented then
            lines[commented] = new
        elseif not active and not reset then
            lines[#lines + 1] = new
        end
    end
    local err
    f, err = io.open(path, "w")
    local ok = f
    if f then
        ok, err = f:write(table.concat(lines, "\n"), "\n")
        local closed, close_err = f:close()
        ok, err = ok and closed, err or close_err
    end
    if not ok then
        msg.error("cannot write the settings: " .. tostring(err))
        osd("cannot write the settings\n" .. tostring(err))
    end
    return ok
end

local function save_default()
    if write_config(false) then
        local text = "saved as default: " .. mode_name(o.mode, o.quality)
        if o.mode ~= "bicubic" then
            text = text .. ", strength " .. percent(o["strength_" .. o.mode])
        end
        for _, pass in ipairs({"denoise", "deblur"}) do
            if o[pass] ~= "off" then
                text = ("%s, %s_%s"):format(text, capital(pass), capital(o[pass]))
            end
        end
        msg.info(text)
        osd(o.enabled and text or text .. ", turned off")
    end
end

local function reset_default()
    for name, value in pairs(ORIGINAL) do
        o[name] = value
    end
    if write_config(true) then
        msg.info("reset to default")
        user_update("reset to default")
    end
end

-- Lists every mode. Picking an upscaling mode switches to it; picking a denoise or
-- deblur mode adds it, or removes it if it is already on.
local function open_menu()
    if not has_input or not input.select then
        osd("the menu needs mpv 0.38 or newer")
        return
    end
    local current = o.quality == "auto" and running or mode_name(o.mode, o.quality)
    local items, selected = {}, 1
    for i, entry in ipairs(MENU) do
        local number, kind, level = unpack(entry)
        local is_pass = kind == "denoise" or kind == "deblur"
        local name, on
        if kind == "off" then
            name, on = "Off", not o.enabled
        elseif is_pass then
            name = capital(kind) .. "_" .. capital(level)
            on = o.enabled and o[kind] == level
        else
            name = mode_name(kind, level)
            on = o.enabled and name == current
        end
        if on and not is_pass then
            selected = i
        end
        local text = ("%s %2s  %s"):format(on and "●" or "○", number, name)
        local strength = o["strength_" .. kind]
        if strength and strength < 1 then
            text = ("%s (strength %s)"):format(text, percent(strength))
        end
        items[i] = text
    end
    local actions = {save_default, reset_default}
    items[#MENU + 1] = "Save current settings as default"
    items[#MENU + 2] = "Reset to default"
    input.select({
        prompt = "RTX VSR mode:",
        items = items,
        default_item = selected,
        submit = function(i)
            if not MENU[i] then
                actions[i - #MENU]()
                return
            end
            local _, kind, level = unpack(MENU[i])
            local was_on = o.enabled
            o.enabled = kind ~= "off"
            if kind == "off" then
                user_update()
            elseif kind == "denoise" or kind == "deblur" then
                o[kind] = was_on and o[kind] == level and "off" or level
                user_update(kind .. " " .. o[kind])
            else
                o.mode = kind
                o.quality = level or o.quality
                user_update(mode_name(kind, level))
            end
        end,
    })
end

local function check_options()
    local function check(name, list)
        for _, v in ipairs(list) do
            if v == o[name] then
                return
            end
        end
        msg.error(("invalid %s '%s', using '%s'"):format(name, o[name], list[1]))
        o[name] = list[1]
    end
    check("quality", QUALITIES)
    check("mode", MODES)
    check("denoise", LEVELS)
    check("deblur", LEVELS)
    for mode in pairs(NVIDIA_NAMES) do
        local name = "strength_" .. mode
        o[name] = math.min(math.max(o[name], 0), 1)
    end
    o.min_scale = math.max(o.min_scale, 1)
end

options.read_options(o, "vsr", function()
    check_options()
    failed = nil
    schedule_update()
end)
check_options()

local function bind(key, name, fn)
    mp.add_key_binding(key ~= "" and key or nil, name, fn)
end
bind(o.key_toggle, "toggle", toggle)
bind(o.key_quality, "cycle-quality", cycle_quality)
bind(o.key_mode, "cycle-mode", cycle_mode)
bind(o.key_strength, "cycle-strength", cycle_strength)
bind(o.key_menu, "menu", open_menu)
bind(o.key_denoise, "cycle-denoise", function() cycle_pass("denoise") end)
bind(o.key_deblur, "cycle-deblur", function() cycle_pass("deblur") end)

for _, name in ipairs({"video-dec-params", "osd-dimensions", "current-tracks/video",
                       "container-fps", "speed", "video-crop"}) do
    mp.observe_property(name, "native", schedule_update)
end

-- Resuming a file must not bring back a filter made for another window size.
mp.commandv("change-list", "watch-later-options", "remove", "vf")

mp.register_event("end-file", function()
    update_timer:kill()
    remove_filter()
    failed = nil
    if window_resize ~= nil then
        mp.set_property_native("auto-window-resize", window_resize)
        window_resize = nil
    end
end)
mp.register_event("shutdown", function()
    os.remove(status_file)
end)
