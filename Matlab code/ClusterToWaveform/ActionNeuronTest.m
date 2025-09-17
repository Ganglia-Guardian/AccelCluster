close all;
clear;
clc;
% Get full path of current file
currentFilePath = mfilename('fullpath');

% Optionally get just the folder path (without filename)
[currentFolder, ~, ~] = fileparts(currentFilePath);

disp(['Full path: ', currentFilePath]);
disp(['Folder only: ', currentFolder]);

addpath(strcat(currentFolder,'\Utilities'))

%% Parameters
filename = 'session_1_out.mat';
windowSize = 60;

%% Load Data
[Library, Clusters, na_timestamps] = loadSessionData(filename);

%% Prepare Combined idx_ts
idx_ts_combined = prepareIdxTs(Clusters.idx_ts, na_timestamps, windowSize);
idx_ts_combined(:,1) = idx_ts_combined(:,1) - idx_ts_combined(1,1);

%% Get Waveform Data
T = readtable("C_z_scores_formattted.csv");
data = table2array(T);
clear T;
data = data(2:end,:);

%% === STEP 0: Prep ===
behav_ts_sec = idx_ts_combined(:,1);
cluster_labels = idx_ts_combined(:,2);

neuron_ts_ms = data(:,1);  % timestamps in ms
neuron_signals = data(:,2:end);

valid_rows = ~isnan(idx_ts_combined(:, 2));
unique_clusters = unique(cluster_labels(valid_rows, :));
n_clusters = numel(unique_clusters);

% Convert behavioral timestamps to ms for alignment
behav_ts_ms = behav_ts_sec * 1000;

%% === STEP 1: Group into bouts per cluster ===
% We'll store index ranges for each cluster
cluster_index_ranges = cell(n_clusters, 1);

% for shuffling
n_neurons = size(data, 2) - 1;
n_timepoints = size(data, 1);
num_shuffles = 10000;

% Initialize cell array to hold null distributions
null_distributions = cell(n_clusters, 1);

for c = 1:n_clusters
    disp(c)
    this_cluster = unique_clusters(c);

    % Find timestamps where this cluster is active
    is_current = cluster_labels == this_cluster;
    ts_this_cluster = behav_ts_ms(is_current);

    % Group contiguous timepoints into bouts
    % Assume sampling is regular (or near-regular), e.g. 50ms
    diffs = diff(ts_this_cluster);
    gap_threshold = 301; % framerate of behavior is around 300 ms 
    break_points = [0; find(diffs > gap_threshold); numel(ts_this_cluster)];

    % Loop through bouts
    idx_ranges = {};
    for b = 1:numel(break_points)-1
        bout_start = ts_this_cluster(break_points(b)+1);
        bout_end   = ts_this_cluster(break_points(b+1));

        % Find closest neuron time indices
        [~, i_start] = min(abs(neuron_ts_ms - bout_start));
        [~, i_end]   = min(abs(neuron_ts_ms - bout_end));

        idx_ranges{end+1} = i_start:i_end;
    end

    cluster_index_ranges{c} = idx_ranges;  % Store all bouts for this cluster

    % Get Averages for each neuron
    bouts = cluster_index_ranges{c};
    all_activity = [];

    for b = 1:numel(bouts)
        idx_range = bouts{b};
        if isempty(idx_range)
            continue;
        end

        % Get neural activity during this bout
        % Exclude timestamp column
        bout_activity = data(idx_range, 2:end);  % [frames x neurons]

        % Collect all activity across bouts
        all_activity = [all_activity; bout_activity];
    end

    if ~isempty(all_activity)
        % Average activity across timepoints for each neuron
        avg_activity_per_cluster(c, :) = mean(all_activity, 1);
    end

    % shuffle 
    bout_durations = cellfun(@numel, bouts);  % durations in frames

    % Preallocate: [num_shuffles x n_neurons]
    null_avg_activity = zeros(num_shuffles, n_neurons);

    for s = 1:num_shuffles
        all_fake_segments = [];

        for b = 1:numel(bouts)
            dur = bout_durations(b);

            % Max index start to avoid going beyond time range
            max_start = n_timepoints - dur;
            if max_start <= 1
                
                continue;  % skip if segment can't fit
            end

            % Randomly choose start index
            start_idx = randi([1, max_start]);
            end_idx = start_idx + dur - 1;

            % Extract random segment
            fake_segment = data(start_idx:end_idx, 2:end);  % exclude timestamps
            all_fake_segments = [all_fake_segments; fake_segment];
        end

        if ~isempty(all_fake_segments)
            null_avg_activity(s, :) = mean(all_fake_segments, 1);
        else
            null_avg_activity(s, :) = NaN;  % fallback
        end
    end

    null_distributions{c} = null_avg_activity;
end
