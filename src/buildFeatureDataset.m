function [X, Y] = buildFeatureDataset(T, cfg, filters, augmentTrain, filterMode, pitchMethod)
% buildFeatureDataset Loops over a manifest table, preprocesses each clip,
% optionally adds +/-2 semitone augmented rows, and extracts 69 features per row.
%
% Inputs:
%   T            - Manifest table (Ttrain, Tval, or Ttest) with .filepath and .label
%   cfg          - Configuration struct from config() (optional)
%   filters      - Filter struct from designFilters(cfg.fs) (optional)
%   augmentTrain - Logical flag; if true, triples dataset with -2 and +2 semitones (default: false)
%   filterMode   - 'bp' (default), 'lp', 'hp', or 'none'
%   pitchMethod  - 'acf' (default), 'cepstrum', or 'hps'
%
% Outputs:
%   X            - [nRows x 69] double feature matrix
%   Y            - [nRows x 1] double label vector (1 = Speech, 2 = Music, 3 = Noise)

    if nargin < 2 || isempty(cfg)
        cfg = config();
    end
    if nargin < 3 || isempty(filters)
        filters = designFilters(cfg.fs);
    end
    if nargin < 4 || isempty(augmentTrain), augmentTrain = false; end
    if nargin < 5 || isempty(filterMode),   filterMode   = 'bp';  end
    if nargin < 6 || isempty(pitchMethod),  pitchMethod  = 'acf'; end

    nClips = height(T);
    mult   = 1 + 2 * double(augmentTrain); % 3x rows if augmented, 1x otherwise
    nRows  = nClips * mult;

    X = zeros(nRows, 69);
    Y = zeros(nRows, 1);

    rowIdx = 1;
    for i = 1:nClips
        xRaw   = loadAudio(T.filepath{i}, cfg);
        xClean = preprocess(xRaw, cfg.fs, filterMode, filters);
        lbl    = T.label(i);

        % Original clip
        X(rowIdx, :) = extractFeatures(xClean, cfg.fs, cfg, pitchMethod);
        Y(rowIdx)    = lbl;
        rowIdx       = rowIdx + 1;

        % Training-only pitch shift augmentation (-2 and +2 semitones)
        if augmentTrain
            shifts = [-2, +2];
            for s = 1:2
                xShift      = pitchShift(xClean, cfg.fs, shifts(s));
                xShiftClean = preprocess(xShift, cfg.fs, filterMode, filters);
                X(rowIdx, :) = extractFeatures(xShiftClean, cfg.fs, cfg, pitchMethod);
                Y(rowIdx)    = lbl;
                rowIdx       = rowIdx + 1;
            end
        end

        if mod(i, 250) == 0 || i == nClips
            fprintf('  Processed %d / %d clips...\n', i, nClips);
        end
    end
end