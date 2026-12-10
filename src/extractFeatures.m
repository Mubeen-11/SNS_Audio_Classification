function featVec = extractFeatures(xClean, fs, cfg, pitchMethod)
% extractFeatures Extracts the fixed 69-element feature row vector from a
% preprocessed 1D signal xClean.
%
% Feature order (69 total):
%   [1:6]   timeFeatures (6)
%   [7:9]   pitchFeatures (3)
%   [10:61] computeMFCC: mean/std MFCC (26) + mean/std Delta-MFCC (26)
%   [62:69] spectralFeatures (8)
%
% Inputs:
%   xClean      - Preprocessed 1D audio vector (e.g., 48000 x 1 at 16 kHz)
%   fs          - Sampling rate in Hz (optional; defaults to cfg.fs = 16000)
%   cfg         - Configuration struct from config() (optional)
%   pitchMethod - 'acf' (default), 'cepstrum', or 'hps'
%
% Output:
%   featVec     - 1 x 69 double row vector

    if nargin < 3 || isempty(cfg)
        cfg = config();
    end
    if nargin < 2 || isempty(fs)
        fs = cfg.fs;
    end
    if nargin < 4 || isempty(pitchMethod)
        pitchMethod = 'acf';
    end

    if isfield(cfg, 'numMFCC'),    nCoef = cfg.numMFCC;    else, nCoef = cfg.nMFCC;       end
    if isfield(cfg, 'numMelFilt'), nFilt = cfg.numMelFilt; else, nFilt = cfg.nMelFilters; end

    % 1. Frame signal at 25 ms (general) and 40 ms (pitch)
    fr25 = frameSignal(xClean, fs, cfg.frameMs, cfg.hopMs, true);
    fr40 = frameSignal(xClean, fs, cfg.pitchFrameMs, cfg.hopMs, true);

    % 2. Extract feature blocks
    fTime         = timeFeatures(fr25);                                        % 1x6
    [f0C, vF]     = pitchTrack(fr40, fs, pitchMethod, cfg.fmin, cfg.fmax);
    fPitch        = pitchFeatures(f0C, vF);                                    % 1x3
    [~, ~, fMFCC] = computeMFCC(fr25, fs, nCoef, nFilt, cfg.nfft);             % 1x52
    fSpec         = spectralFeatures(fr25, fs, cfg.nfft);                      % 1x8

    % 3. Concatenate into 1x69 row vector
    featVec = [fTime, fPitch, fMFCC, fSpec];
end