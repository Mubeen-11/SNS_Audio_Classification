function x = loadAudio(filepath, cfg)
% loadAudio Reads an audio file, converts to mono, resamples to cfg.fs,
% and pads/center-crops to exactly cfg.numSamples (48,000 samples).
%
% Inputs:
%   filepath - Full path to .wav or .flac audio file
%   cfg      - Configuration struct from config() (optional)
%
% Output:
%   x        - Standardized 48,000 x 1 mono column vector at 16 kHz

    if nargin < 2 || isempty(cfg)
        cfg = config();
    end

    assert(isfile(filepath), 'Audio file not found: %s', filepath);
    [raw, fs0] = audioread(filepath);

    % 1. Convert stereo/multi-channel to mono column vector
    x = mean(raw, 2);

    % 2. Resample to target sampling rate (16 kHz)
    if fs0 ~= cfg.fs
        x = resample(x, cfg.fs, fs0);
    end

    % 3. Enforce exact clip length (48,000 samples = 3.0 s)
    x = x(:);
    N = numel(x);
    targetN = cfg.numSamples;

    if N < targetN
        % Zero-pad at the end
        x = [x; zeros(targetN - N, 1)];
    elseif N > targetN
        % Center-crop to avoid leading/trailing silence
        startIdx = floor((N - targetN) / 2) + 1;
        x = x(startIdx : startIdx + targetN - 1);
    end
end