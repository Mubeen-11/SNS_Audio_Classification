% run_phase1.m
% Executes Phase 1: builds balanced manifest, performs group-wise split,
% verifies zero leakage and valid file paths, and saves splits to data/.

clear; clc;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

usDir     = fullfile(projectRoot, 'data', 'UrbanSound8K');
speechDir = fullfile(projectRoot, 'data', 'Speech', 'LibriSpeech', 'dev-clean');
if ~isfolder(speechDir)
    speechDir = fullfile(projectRoot, 'data', 'Speech');
end

% 1. Build manifest (~1000 per class = 3000 total)
T = buildManifest(usDir, speechDir, 1000);

% 2. Verify all filepaths exist on disk
existsMask = cellfun(@isfile, T.filepath);
assert(all(existsMask), '%d file paths in manifest do not exist on disk!', sum(~existsMask));

% 3. Split by fold/speaker
[Ttrain, Tval, Ttest] = splitByGroup(T);

% 4. Print summary diagnostics
fprintf('=== Phase 1 Manifest & Split Verification ===\n');
fprintf('Total clips : %d (all file paths verified)\n', height(T));
fprintf('Train clips : %d | Val clips: %d | Test clips: %d\n\n', ...
    height(Ttrain), height(Tval), height(Ttest));

fprintf('--- Class Counts Across Splits ---\n');
disp(groupsummary(Ttrain, 'className'));
disp(groupsummary(Tval,   'className'));
disp(groupsummary(Ttest,  'className'));

% 5. Save splits for Phase 2+
outMat = fullfile(projectRoot, 'data', 'manifest_splits.mat');
save(outMat, 'T', 'Ttrain', 'Tval', 'Ttest');
fprintf('Saved splits to: %s\n', outMat);