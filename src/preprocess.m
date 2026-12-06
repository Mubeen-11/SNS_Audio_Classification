function xClean = preprocess(x, fs, mode, filters)
% preprocess Removes DC offset, normalizes amplitude to [-1, 1], and applies
% zero-phase Butterworth filtering.
%
% Inputs:
%   x       - 1D column vector from loadAudio
%   fs      - Sampling frequency (Hz, optional; defaults to cfg.fs = 16000)
%   mode    - 'bp' (default bandpass), 'lp' (lowpass), 'hp' (highpass), or 'none'
%   filters - Optional precomputed struct from designFilters(fs)
%
% Output:
%   xClean  - DC-free, filtered, peak-normalized 48,000 x 1 waveform

    if nargin < 2 || isempty(fs)
        cfg = config();
        fs = cfg.fs;
    end
    if nargin < 3 || isempty(mode)
        mode = 'bp';
    end
    if nargin < 4 || isempty(filters)
        filters = designFilters(fs);
    end

    % 1. Remove DC offset
    x = x(:) - mean(x);

    % 2. Normalize peak amplitude to 1
    peakVal = max(abs(x));
    if peakVal > 0
        x = x / (peakVal + eps);
    end

    % 3. Apply zero-phase digital filter
    switch lower(mode)
        case 'bp'
            xClean = filtfilt(filters.bp.b, filters.bp.a, x);
        case 'lp'
            xClean = filtfilt(filters.lp.b, filters.lp.a, x);
        case 'hp'
            xClean = filtfilt(filters.hp.b, filters.hp.a, x);
        case 'none'
            xClean = x;
        otherwise
            error('Unknown filter mode: %s. Use ''bp'', ''lp'', ''hp'', or ''none''.', mode);
    end
    
    % 4. Remove any residual filter boundary mean & re-normalize to [-1, 1]
    xClean = xClean - mean(xClean);
    peakAfter = max(abs(xClean));
    if peakAfter > 0
        xClean = xClean / (peakAfter + eps);
    end
end