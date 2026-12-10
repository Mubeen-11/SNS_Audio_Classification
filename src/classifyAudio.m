function [predLabel, confidence, probs, xClean] = classifyAudio(filepath, net, mu, sg, cfg, filters)
% classifyAudio Runs end-to-end inference on a single audio file using the
% exact training preprocessing, feature extraction, and Z-score constants.
%
% Inputs:
%   filepath   - Path to input audio file (.wav, .flac, etc.)
%   net        - Trained MATLAB patternnet model from trainNN
%   mu         - 1x69 training feature mean vector from features_cache.mat
%   sg         - 1x69 training feature std vector from features_cache.mat
%   cfg        - Configuration struct from config() (optional)
%   filters    - Filter struct from designFilters(cfg.fs) (optional)
%
% Outputs:
%   predLabel  - Predicted class string ('Speech', 'Music', or 'Noise')
%   confidence - Winning softmax probability in [0, 1]
%   probs      - 1x3 row vector of class probabilities [Speech, Music, Noise]
%   xClean     - Preprocessed 48000x1 waveform (for plotting/playback)

    if nargin < 5 || isempty(cfg)
        cfg = config();
    end
    if nargin < 6 || isempty(filters)
        filters = designFilters(cfg.fs);
    end

    % 1. Identical preprocessing and 69-D feature extraction
    xRaw    = loadAudio(filepath, cfg);
    xClean  = preprocess(xRaw, cfg.fs, 'bp', filters);
    featVec = extractFeatures(xClean, cfg.fs, cfg, 'acf');

    % 2. Standardize with training set mu and sg
    featNorm = (featVec - mu) ./ sg;

    % 3. Forward pass through trained MLP (column vector input)
    probs = net(featNorm');
    [confidence, classIdx] = max(probs);

    predLabel = cfg.classes{classIdx};
    probs     = probs(:)'; % Return as 1x3 row [Speech, Music, Noise]
end