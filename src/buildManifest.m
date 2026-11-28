function T = buildManifest(usDir, speechDir, targetPerClass)
% buildManifest Creates a balanced table of audio files for Speech, Music, and Noise.
%
% Inputs (all optional - defaults to project data/ paths):
%   usDir          - Path to UrbanSound8K folder (default: data/UrbanSound8K)
%   speechDir      - Path to LibriSpeech dev-clean (default: data/Speech/LibriSpeech/dev-clean)
%   targetPerClass - Target number of clips per class (default: 1000)
%
% Output:
%   T              - Table with columns: filepath, label, className, subClass, group

    % Resolve default paths relative to project root (D:\Beanie\SNS_Audio_Classification)
    projectRoot = fileparts(fileparts(mfilename('fullpath')));
    if nargin < 1 || isempty(usDir)
        usDir = fullfile(projectRoot, 'data', 'UrbanSound8K');
    end
    if nargin < 2 || isempty(speechDir)
        speechDir = fullfile(projectRoot, 'data', 'Speech', 'LibriSpeech', 'dev-clean');
    end
    if nargin < 3 || isempty(targetPerClass)
        targetPerClass = 1000;
    end

    rng(42); % Fixed seed for reproducible sampling across all teammates

    %% 1. Parse UrbanSound8K Metadata (Class 2: Music & Class 3: Noise)
    csvPath = fullfile(usDir, 'UrbanSound8K.csv');
    if ~isfile(csvPath)
        csvCandidates = dir(fullfile(usDir, '**', 'UrbanSound8K.csv'));
        assert(~isempty(csvCandidates), 'UrbanSound8K.csv not found inside %s', usDir);
        csvPath = fullfile(csvCandidates(1).folder, csvCandidates(1).name);
    end
    meta = readtable(csvPath);

    % Detect whether wav files sit in usDir/foldX or usDir/audio/foldX
    if isfolder(fullfile(usDir, 'fold1'))
        audioBase = usDir;
    else
        audioBase = fullfile(usDir, 'audio');
    end

    % --- Class 2: Music (1,000 street_music clips) ---
    musicRows = meta(strcmp(meta.class, 'street_music'), :);
    nMusic = min(height(musicRows), targetPerClass);
    musicRows = musicRows(randperm(height(musicRows), nMusic), :);
    musicTable = makeUrbanTable(musicRows, audioBase, 2, 'Music');

    % --- Class 3: Noise (8 classes x 125 = 1,000 clips; drop children_playing) ---
    noiseClasses = {'air_conditioner', 'car_horn', 'dog_bark', 'drilling', ...
                    'engine_idling', 'gun_shot', 'jackhammer', 'siren'};
    perSubClass = floor(targetPerClass / numel(noiseClasses));
    noiseTables = cell(numel(noiseClasses), 1);

    for k = 1:numel(noiseClasses)
        subRows = meta(strcmp(meta.class, noiseClasses{k}), :);
        nTake = min(height(subRows), perSubClass);
        subRows = subRows(randperm(height(subRows), nTake), :);
        noiseTables{k} = makeUrbanTable(subRows, audioBase, 3, 'Noise');
    end
    noiseTable = vertcat(noiseTables{:});

    %% 2. Parse LibriSpeech dev-clean (Class 1: Speech)
    flacFiles = dir(fullfile(speechDir, '**', '*.flac'));
    assert(~isempty(flacFiles), 'No .flac files found inside %s', speechDir);

    nSpeech = min(numel(flacFiles), targetPerClass);
    flacFiles = flacFiles(randperm(numel(flacFiles), nSpeech));

    filepath  = cell(nSpeech, 1);
    label     = ones(nSpeech, 1);
    className = repmat({'Speech'}, nSpeech, 1);
    subClass  = repmat({'librispeech'}, nSpeech, 1);
    group     = cell(nSpeech, 1);

    for i = 1:nSpeech
        filepath{i} = fullfile(flacFiles(i).folder, flacFiles(i).name);
        % Filename format: <speakerID>-<chapterID>-<utteranceID>.flac
        parts = split(flacFiles(i).name, '-');
        group{i} = ['spk_' parts{1}];
    end
    speechTable = table(filepath, label, className, subClass, group);

    %% 3. Combine & Shuffle Manifest
    T = [speechTable; musicTable; noiseTable];
    T = T(randperm(height(T)), :);
end

function tbl = makeUrbanTable(rows, audioBase, labelNum, labelStr)
    n = height(rows);
    filepath  = cell(n, 1);
    label     = repmat(labelNum, n, 1);
    className = repmat({labelStr}, n, 1);
    subClass  = cellstr(rows.class);
    group     = cell(n, 1);

    for i = 1:n
        foldStr = sprintf('fold%d', rows.fold(i));
        filepath{i} = fullfile(audioBase, foldStr, char(rows.slice_file_name(i)));
        group{i} = foldStr;
    end
    tbl = table(filepath, label, className, subClass, group);
end