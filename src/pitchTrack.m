function [f0Contour, voicedFlags] = pitchTrack(frames40, fs, method, fmin, fmax)
% pitchTrack Computes frame-by-frame F0 contour and voiced flags across a clip.
%
% Inputs:
%   frames40    - Matrix of size [frameLen x nFrames] (typically 640 x 297 at 40 ms)
%   fs          - Sampling rate in Hz (optional; defaults to cfg.fs = 16000)
%   method      - 'acf' (default), 'cepstrum', or 'hps'
%   fmin        - Minimum pitch frequency in Hz (optional; defaults to cfg.fmin = 60)
%   fmax        - Maximum pitch frequency in Hz (optional; defaults to cfg.fmax = 500)
%
% Outputs:
%   f0Contour   - 1 x nFrames row vector of F0 values in Hz (0 for unvoiced frames)
%   voicedFlags - 1 x nFrames logical row vector indicating voiced frames

    if nargin < 2 || isempty(fs)
        cfg = config();
        fs  = cfg.fs;
    end
    if nargin < 3 || isempty(method)
        method = 'acf';
    end
    if nargin < 4 || isempty(fmin)
        cfg  = config();
        fmin = cfg.fmin;
    end
    if nargin < 5 || isempty(fmax)
        cfg  = config();
        fmax = cfg.fmax;
    end

    nFrames     = size(frames40, 2);
    f0Contour   = zeros(1, nFrames);
    voicedFlags = false(1, nFrames);

    for k = 1:nFrames
        fr = frames40(:, k);
        switch lower(method)
            case 'acf'
                [f0Contour(k), voicedFlags(k)] = pitchACF(fr, fs, fmin, fmax);
            case 'cepstrum'
                [f0Contour(k), voicedFlags(k)] = pitchCepstrum(fr, fs, fmin, fmax);
            case 'hps'
                [f0Contour(k), voicedFlags(k)] = pitchHPS(fr, fs, fmin, fmax);
            otherwise
                error('Unknown pitch method: %s. Use ''acf'', ''cepstrum'', or ''hps''.', method);
        end
    end
end