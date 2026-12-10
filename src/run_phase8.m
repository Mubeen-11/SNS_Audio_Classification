% run_phase8.m
% Executes Phase 8: extracts 69-D features for Train (with +/-2 semitone
% augmentation), Val, and Test splits, computes train-only Z-score scaling,
% verifies finite values, and caches to data/features_cache.mat.

clear; clc;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

cfg     = config();
filters = designFilters(cfg.fs);
load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Ttrain', 'Tval', 'Ttest');

tic;
fprintf('=== Phase 8 Feature Extraction & Scaling ===\n');

fprintf('[1/3] Extracting Training set (with -2 / +2 semitone augmentation)...\n');
[Xtrain, Ytrain] = buildFeatureDataset(Ttrain, cfg, filters, true, 'bp', 'acf');

fprintf('[2/3] Extracting Validation set (clean, no augmentation)...\n');
[Xval, Yval] = buildFeatureDataset(Tval, cfg, filters, false, 'bp', 'acf');

fprintf('[3/3] Extracting Test set (clean, no augmentation)...\n');
[Xtest, Ytest] = buildFeatureDataset(Ttest, cfg, filters, false, 'bp', 'acf');

% Verify no NaN or Inf values exist
assert(~any(~isfinite(Xtrain(:))), 'Xtrain contains NaN or Inf!');
assert(~any(~isfinite(Xval(:))),   'Xval contains NaN or Inf!');
assert(~any(~isfinite(Xtest(:))),  'Xtest contains NaN or Inf!');

% Compute Z-score normalization parameters ONLY on Xtrain
mu = mean(Xtrain, 1);
sg = std(Xtrain, 0, 1);
sg(sg < 1e-8) = 1; % Guard against constant zero-variance columns

XtrainNorm = (Xtrain - mu) ./ sg;
XvalNorm   = (Xval   - mu) ./ sg;
XtestNorm  = (Xtest  - mu) ./ sg;

% Save raw + normalized matrices and scaling constants for Phase 9+
cacheFile = fullfile(projectRoot, 'data', 'features_cache.mat');
save(cacheFile, 'Xtrain', 'Ytrain', 'Xval', 'Yval', 'Xtest', 'Ytest', ...
                'XtrainNorm', 'XvalNorm', 'XtestNorm', 'mu', 'sg');

fprintf('\nDone in %.1f seconds!\n', toc);
fprintf('XtrainNorm: [%d x %d] | XvalNorm: [%d x %d] | XtestNorm: [%d x %d]\n', ...
    size(XtrainNorm,1), size(XtrainNorm,2), ...
    size(XvalNorm,1),   size(XvalNorm,2), ...
    size(XtestNorm,1),  size(XtestNorm,2));
fprintf('Cached features and scaler (mu, sg) to: %s\n', cacheFile);