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

option = 0;
while option ~= 1 && option ~= 2  && option ~= 3
    option = input("Enter 1 for immobile timestamps or 2 for sequence timestamps or 3 for cluster triplet timestamps: ");
end

%% Parameters
filename = 'session_1_out.mat';
windowSize = 60;
n = 3;

%% Load Data
[Library, Clusters, na_timestamps] = loadSessionData(filename);

%% Get Immobile Clusters
imm_clusters = getImmobileClusters(Library);

%% Plot Library
figure;
imagesc(Library.exemplars);
title("Library Exemplars");

%% Prepare Combined idx_ts
idx_ts_combined = prepareIdxTs(Clusters.idx_ts, na_timestamps, windowSize);
idx_ts_immobile_combined = prepareIdxImmobileTs(Clusters.idx_ts, na_timestamps, windowSize, imm_clusters);
%shift to 0
idx_ts_combined(:,1) = idx_ts_combined(:,1) - idx_ts_combined(1,1);
idx_ts_immobile_combined(:,1) = idx_ts_immobile_combined(:,1) - idx_ts_immobile_combined(1,1);

%% Getting Transitions
type = "N/A";
switch option
    % Get Immoble Transition Times (option 1)
    case 1
        type = "immobile";
        immobile_transition_times = getTransitionTimes(idx_ts_immobile_combined, n);
        transition_times = table( ...
            immobile_transition_times(:,1),immobile_transition_times(:,2), ...
            'VariableNames', {'Timestamp', 'Label'});
    % Get Sequence Times (option 2)
    case 2
        type = "sequence";
        cluster_labels = 1:size(Library.exemplars,1);         % Adjust if you have more/fewer clusters
        
        sequence_times_struct = struct();     % Store timestamps for each cluster
        sequence_transition_times = [];
        for c = cluster_labels
            sequence_times_struct.(sprintf('cluster_%d', c)) = [];  % Init field
            count = 0;
        
            for i = 1:(size(idx_ts_combined, 1) - n + 1)
                if all(idx_ts_combined(i:i+n-1, 2) == c)
                    % Confirm this is the *start* of a run
                    if i == 1 || idx_ts_combined(i-1, 2) ~= c
                        sequence_times_struct.(sprintf('cluster_%d', c))(end+1) = idx_ts_combined(i, 1);
                        sequence_transition_times(end+1,1:2) = string(idx_ts_combined(i, 1:2));
                    end
                end
            end
        end
        
        transition_times = table( ...
            sequence_transition_times(:,1),sequence_transition_times(:,2), ...
            'VariableNames', {'Timestamp', 'Label'});

    % Get all triplets (option 3)
    case 3
        type = "triplet";
        timestamps = idx_ts_combined(:, 1);
        clusters_raw = idx_ts_combined(:, 2);
        
        % Collapse consecutive duplicates, keeping track of original indices
        is_diff = [true; diff(clusters_raw) ~= 0];
        clusters_simple = clusters_raw(is_diff);
        timestamps_simple = timestamps(is_diff);  % match timestamps to deduped clusters
        
        % Initialize triplet list
        triplet_list = [];
        
        % Loop through clusters, skipping any triplet that includes a NaN
        for i = 2:(length(clusters_simple) - 1)
            incoming = clusters_simple(i - 1);
            reference = clusters_simple(i);
            outgoing = clusters_simple(i + 1);
            ref_time = timestamps_simple(i);  % timestamp of the reference cluster
        
            if ~any(isnan([incoming, reference, outgoing]))
                triplet_list(end+1, :) = [ref_time, incoming, reference, outgoing];
            end
        end
        % Get Timestamps for Triplets
        sorted_triplet_matrix = sortrows(triplet_list, [3, 2, 4, 1]);
        labels = string(sorted_triplet_matrix(:,2)) + "→" + ...
                 string(sorted_triplet_matrix(:,3)) + "→" + ...
                 string(sorted_triplet_matrix(:,4));
        
        transition_times = table( ...
            sorted_triplet_matrix(:,1), labels, ...
            'VariableNames', {'Timestamp', 'Label'});
end
% Extract triplet components
%timestamps = triplet_list(:, 1);
%triplets = triplet_list(:, 2:4);
%triplet_keys = string(triplets(:,1)) + "→" + string(triplets(:,2)) + "→" + string(triplets(:,3));
%[unique_keys, ~, key_idx] = unique(triplet_keys);
%timestamp_groups = cell(length(unique_keys), 1);
%for i = 1:length(key_idx)
%    timestamp_groups{key_idx(i)}(end+1) = timestamps(i);
%end%%%

% --- Extract numeric triplet columns back from TripletKey strings ---
%split_vals = split(unique_keys, "→");
%incoming = str2double(split_vals(:,1));
%eference = str2double(split_vals(:,2));
%outgoing = str2double(split_vals(:,3));%

% --- Create table with separate numeric columns ---
%triplet_table = table(incoming, reference, outgoing, timestamp_groups, ...
%    'VariableNames', {'Incoming', 'Reference', 'Outgoing', 'Timestamps'});

% --- Sort by Reference, then Incoming, then Outgoing ---
%triplet_table = sortrows(triplet_table, {'Reference', 'Incoming', 'Outgoing'});



%% Visualization Number of clusters

% Count unique triplets
%[unique_triplets, ~, ic] = unique(triplet_list(:,2:end), 'rows');
%counts = accumarray(ic, 1);

% Combine and sort by: reference, incoming, outgoing
%cluster_triplets = [unique_triplets, counts];
%cluster_triplets = sortrows(cluster_triplets, [2 1 3]);

% Extract the cluster indices (2nd column)
%clusters = idx_ts_combined(:, 2);

% Remove NaNs (if needed, to avoid errors in counting)
%clusters_no_nan = clusters(~isnan(clusters));

% Count occurrences of each unique cluster
%[unique_clusters, ~, cluster_idx] = unique(clusters_no_nan);
%cluster_counts = accumarray(cluster_idx, 1);

% Sort and get top 20
%m =30;
%[counts_sorted, sort_idx] = sort(cluster_counts, 'descend');
%top_clusters = unique_clusters(sort_idx(1:min(m, end)));
%top_counts = counts_sorted(1:min(m, end));

% Bar plot
%figure(2);
%bar(top_counts)
%xticks(1:length(top_clusters))
%xticklabels(string(top_clusters))
%xtickangle(45)
%xlabel('Cluster Number')
%ylabel('Occurrence Count')
%title('Top 20 Most Frequent Clusters')

% Visualization v1 Bar Graph
%figure(10);
% Create string labels like '12→10→16'
%triplet_labels = strcat(string(cluster_triplets(:,1)), "→", ...
%                        string(cluster_triplets(:,2)), "→", ...
%                        string(cluster_triplets(:,3)));

% Sort by count
%[counts_sorted, sort_idx] = sort(cluster_triplets(:,4), 'descend');
%labels_sorted = triplet_labels(sort_idx);

% Plot top N
%top_n = 20;  % change as needed
%bar(counts_sorted(1:top_n))
%xticks(1:top_n)
%xticklabels(labels_sorted(1:top_n))
%xtickangle(45)
%ylabel('Count')
%title('Top Cluster Triplets')

% Extract the Label column
labels = transition_times.Label;

% Ensure it's a string array
if iscell(labels)
    labels = string(labels);
end

% Count frequency of each label
[unique_labels, ~, idx] = unique(labels);
counts = accumarray(idx, 1);

% Sort and get top 20
[counts_sorted, sort_idx] = sort(counts, 'descend');
top_labels = unique_labels(sort_idx(1:min(20, end)));
top_counts = counts_sorted(1:min(20, end));

% Plot bar graph
figure;
bar(top_counts);
xticks(1:length(top_labels));
xticklabels(top_labels);
xtickangle(45);
ylabel('Count');
title('Top 20 Most Frequent Triplet Labels (transition\_times)');
grid on;
%% Get Waveform Data
T = readtable("C_z_scores_formatted.csv");
data = table2array(T);
clear T;
data = data(2:end,:);

% convert timestamps to seconds (currently in miliseconds
data(:,1) = data(:,1) / 1000;

%% Sync Data
threshold = .05;  

event_windows = {};   % each row will hold: [triplet_timestamp, incoming, ref, out, window_data]
window_radius = 100;
data_timestamps = data(:,1);
neural_data = data(:, 2:end);  % n neurons


for i = 1:size(transition_times, 1)
    event_ts = transition_times.Timestamp(i);
    label  = transition_times.Label(i);
    
    % Find nearest data timestamp
    [min_diff, idx] = min(abs(data_timestamps - event_ts));
    
    if min_diff <= threshold
        % Define window bounds
        start_idx = idx - window_radius;
        end_idx   = idx + window_radius - 1;

        % Only keep windows that fully fit within the data range
        if start_idx >= 1 && end_idx <= size(data, 1)
            data_window = neural_data(start_idx:end_idx, :);  % 40 x n window
            event_windows{end+1, 1} = event_ts;
            event_windows{end, 2} = label;
            event_windows{end, 3} = data_window;  % 40 x n matrix
        end
    end
end

save('event_windows_struct.mat', 'event_windows', "window_radius", "type", "transition_times");
