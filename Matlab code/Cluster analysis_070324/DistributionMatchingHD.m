close all; clear; clc;

%% Add paths

% Get full path of current file
steamlinedFilePath = mfilename('fullpath');

% Get folder path of pipeline
[currentFolder, ~, ~] = fileparts(steamlinedFilePath);
[baseParentFolder, ~, ~] = fileparts(currentFolder);
[parentFolder, ~, ~] = fileparts(baseParentFolder);
disp(['Full path: ', steamlinedFilePath]);
disp(['Folder only: ', parentFolder]);

% go to folder with raw csv files to process
origin = parentFolder; % added 6/10/2025 by Hadent for easier implementation ( NO NEED TO CHANGE )
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Online')))


%% Load .mat files
f = dir('*.mat');

importedmat = struct('name', {}, 'mat', {});
for k = 1:numel(f)
    a = load(f(k).name);
    importedmat(k).name = f(k).name;
    importedmat(k).mat = a;
end

%% Display files
for i = 1:numel(importedmat)
    fprintf('%d: %s\n', i, importedmat(i).name);
end

%% Choose reference library
list = input('Select reference library index: ');
matchinglibrary = importedmat(list).mat.Library;

%% Visualize reference clusters (optional)
figure;
num_ref_clusters = numel(matchinglibrary.clusters);
for i = 1:num_ref_clusters
    subplot(ceil(sqrt(num_ref_clusters)), ceil(sqrt(num_ref_clusters)), i);
    imagesc(matchinglibrary.clusters{1,i});
    title(sprintf('Ref %d', i));
end

%% Feature grouping for EMD
feature_groups = [1 11; 12 22; 23 28; 29 30];

numDatasets = numel(importedmat);

results = struct;

threshold = 0.8;
%% Find Cluster Feature Sizes

cluster_feature_sizes = [10, 10, 6, 2];
% ---- DEFINE DATASET GROUPS ----
open_idx = [2 3];     % <-- change to your actual indices
high_idx = [1];        % <-- change to your actual indices

lambda = 1.2;          % penalty weight

% ---- CONFIG SEARCH FOR BEST FEATURE SIZES ----

configs = {
    % % ---- LOW RESOLUTION (coarse, more generalization) ----
    [4 4 4 2]
    [5 5 5 2]
    [6 6 4 2]
    [6 6 6 3]

    % ---- BALANCED SMALL ----
    [8 8 6 4]
    [8 8 8 4]
    [8 8 6 2]
    [8 8 5 3]

    % ---- MEDIUM (baseline region) ----
    [10 10 6 2]
    [10 10 8 4]
    [10 10 10 5]
    [10 8 6 2]
    [10 12 6 2]

    % ---- SLIGHTLY HIGHER DETAIL ----
    [12 12 8 4]
    [12 12 10 5]
    [12 10 8 4]
    [12 14 8 4]

    % ---- HIGH RESOLUTION ----
    [15 15 10 5]
    [15 15 12 6]
    [15 15 12 8]
    [15 12 10 5]
    [15 18 10 5]

    % ---- VERY HIGH (can overfit) ----
    [18 18 12 6]
    [20 20 10 5]
    [20 20 15 8]

    % ---- FRONT-HEAVY (emphasize early features) ----
    [12 12 4 2]
    [15 15 6 2]
    [18 18 6 3]
    [20 20 8 4]

    % ---- BACK-HEAVY (test later feature importance) ----
    [8 8 10 6]
    [10 10 12 6]
    [12 12 14 8]

    % ---- ASYMMETRIC (very important to test) ----
    [12 8 6 2]
    [8 12 6 2]
    [15 10 8 4]
    [10 15 8 4]

    % ---- EXTREME CONTRAST ----
    [20 20 4 2]
    [20 20 6 2]
    [15 15 4 2]

    % ---- ULTRA COARSE LAST FEATURES ----
    [10 10 6 1]
    [12 12 8 1]
    [15 15 10 1]

};

best_score = -inf;

for c = 1:length(configs)

    cluster_feature_sizes = configs{c};

    % Build cluster_space_bins
    ends = cumsum(cluster_feature_sizes);
    starts = ends - cluster_feature_sizes + 1;
    cluster_space_bins = [starts' ends'];

    %% ---- OPEN vs OPEN (maximize) ----
    m_open_total = 0;
    count_open = 0;

    for i = 1:length(open_idx)
        for j = i+1:length(open_idx)

            m = computeMatches( ...
                importedmat(open_idx(i)).mat.Library, ...
                importedmat(open_idx(j)).mat.Library, ...
                feature_groups, cluster_feature_sizes, cluster_space_bins, threshold);

            m_open_total = m_open_total + m;
            count_open = count_open + 1;
        end
    end

    if count_open > 0
        m_open_avg = m_open_total / count_open;
    else
        m_open_avg = 0;
    end

    %% ---- HIGH vs HIGH (maximize) ----
    m_high_total = 0;
    count_high = 0;

    for i = 1:length(high_idx)
        for j = i+1:length(high_idx)

            m = computeMatches( ...
                importedmat(high_idx(i)).mat.Library, ...
                importedmat(high_idx(j)).mat.Library, ...
                feature_groups, cluster_feature_sizes, cluster_space_bins, threshold);

            m_high_total = m_high_total + m;
            count_high = count_high + 1;
        end
    end

    if count_high > 0
        m_high_avg = m_high_total / count_high;
    else
        m_high_avg = 0;
    end

    %% ---- OPEN vs HIGH (minimize) ----
    m_cross_total = 0;
    count_cross = 0;

    for i = 1:length(open_idx)
        for j = 1:length(high_idx)

            m = computeMatches( ...
                importedmat(open_idx(i)).mat.Library, ...
                importedmat(high_idx(j)).mat.Library, ...
                feature_groups, cluster_feature_sizes, cluster_space_bins, threshold);

            m_cross_total = m_cross_total + m;
            count_cross = count_cross + 1;
        end
    end

    if count_cross > 0
        m_cross_avg = m_cross_total / count_cross;
    else
        m_cross_avg = 0;
    end

    %% ---- FINAL SCORE ----
    score = m_open_avg + m_high_avg - lambda * m_cross_avg;

    fprintf(['Config %s → ', ...
        'open-open: %.2f | high-high: %.2f | open-high: %.2f | score: %.2f\n'], ...
        mat2str(cluster_feature_sizes), ...
        m_open_avg, m_high_avg, m_cross_avg, score);

    if score > best_score
        best_score = score;
        best_config = cluster_feature_sizes;
    end
end

disp('Best config:');
disp(best_config);

cluster_feature_sizes=best_config;
cluster_feature_sizes = [4,4,4,2];

%% Helper function (defined at bottom)
buildHistFromSamples = @(X) buildHistFromSamplesLocal(X, feature_groups, cluster_feature_sizes);

%% Build Cluster Bins

% Calculate the end indices
ends = cumsum(cluster_feature_sizes);

% Calculate the start indices (end indices minus length plus 1)
starts = ends - cluster_feature_sizes + 1;

% Combine them into a matrix
cluster_space_bins = [starts' ends'];

%% Loop through datasets
for z = 1:numDatasets

    if z == list
        continue;
    end

    fprintf('\nMatching file %d: %s\n', z, importedmat(z).name);

    testlibrary = importedmat(z).mat.Library;

    ref_clusters = matchinglibrary.clusters;
    test_clusters = testlibrary.clusters;

    num_ref = numel(ref_clusters);
    num_test = numel(test_clusters);

    %% Build distributions (histograms)
    ref_hists = cell(num_ref,1);
    for i = 1:num_ref
        ref_hists{i} = buildHistFromSamples(ref_clusters{1,i});
    end

    test_hists = cell(num_test,1);
    for j = 1:num_test
        test_hists{j} = buildHistFromSamples(test_clusters{1,j});
    end

    %% Compute distance matrix using EMD
    D = zeros(num_ref, num_test);

    for i = 1:num_ref
        for j = 1:num_test
            D(i,j) = emd(ref_hists{i}, test_hists{j}, cluster_space_bins);
        end
    end

    %% Hungarian matching
    maxCost = prctile(D(:), threshold); % adjust if needed
    [assignment, cost] = matchpairs(D, maxCost);

    results(z).assignment = assignment;
    results(z).cost = cost;
    results(z).D = D;

    %% 
    ref_ids = assignment(:,1);
    test_ids = assignment(:,2);
    
    match_costs = zeros(size(ref_ids));

    for k = 1:length(ref_ids)
        match_costs(k) = D(ref_ids(k), test_ids(k));
    end
    %% Sort by similarity
    [sorted_costs, sort_idx] = sort(match_costs, 'ascend');

    ref_ids = ref_ids(sort_idx);
    test_ids = test_ids(sort_idx);
    %% Plot Matched Clusters
    figure;
    
    num_matches = size(assignment, 1);
    sgtitle(['Matching Results | Matches: ', num2str(num_matches)]);

    % Reference clusters
    subplot(1,2,1);
    data_matrix = zeros(length(ref_ids), size(ref_hists{1},2));

    for i = 1:length(ref_ids)
        data_matrix(i,:) = ref_hists{ref_ids(i)};
    end

    imagesc(data_matrix);
    yticks(1:length(ref_ids));
    yticklabels(ref_ids);
    title(['Reference: ', importedmat(list).name], 'Interpreter','none');
    xlabel('Features');
    ylabel('Cluster ID');
    colorbar;

    % Test clusters
    subplot(1,2,2);
    data_matrix = zeros(length(test_ids), size(test_hists{1},2));

    for i = 1:length(test_ids)
        data_matrix(i,:) = test_hists{test_ids(i)};
    end

    imagesc(data_matrix);
    yticks(1:length(test_ids));
    yticklabels(test_ids);
    title(['Test: ', importedmat(z).name], 'Interpreter','none');
    xlabel('Features');
    ylabel('Cluster ID');
    colorbar;

end

%% Find common reference clusters across datasets

common_ref_clusters = [];

first = true;

for z = 1:numel(results)
    if isempty(results(z).assignment)
        continue;
    end

    ref_ids = results(z).assignment(:,1);

    if first
        common_ref_clusters = ref_ids;
        first = false;
    else
        common_ref_clusters = intersect(common_ref_clusters, ref_ids);
    end
end

fprintf('\nCommon clusters across datasets:\n');
disp(common_ref_clusters);

%% Helper function definition
function hist_vec = buildHistFromSamplesLocal(X, feature_groups, cluster_feature_sizes)

    %num_bins = 10; % tune as needed
    hist_list = [];

    for g = 1:size(feature_groups,1)

        num_bins = cluster_feature_sizes(g);

        cols = feature_groups(g,1):feature_groups(g,2);
        X_group = X(:, cols);

        values = X_group(:);

        if isempty(values)
            h = zeros(1, num_bins);
        else
            edges = linspace(min(values), max(values), num_bins+1);
            h = histcounts(values, edges);
        end

        % Normalize (ignore frequency)
        if sum(h) > 0
            h = h / sum(h);
        end

        hist_list = [hist_list, h];
    end

    hist_vec = hist_list;
end

%% Compute Matches Helper
function num_matches = computeMatches(libA, libB, feature_groups, cluster_feature_sizes, cluster_space_bins, threshold)

    num_ref = numel(libA.clusters);
    num_test = numel(libB.clusters);

    buildHist = @(X) buildHistFromSamplesLocal(X, feature_groups, cluster_feature_sizes);

    ref_hists = cell(num_ref,1);
    for i = 1:num_ref
        ref_hists{i} = buildHist(libA.clusters{1,i});
    end

    test_hists = cell(num_test,1);
    for j = 1:num_test
        test_hists{j} = buildHist(libB.clusters{1,j});
    end

    D = zeros(num_ref, num_test);

    for i = 1:num_ref
        for j = 1:num_test
            D(i,j) = emd(ref_hists{i}, test_hists{j}, cluster_space_bins);
            
        end
    end

    valid_D = D(~isnan(D));

    if isempty(valid_D)
        warning('Distance matrix is all NaN. Skipping...');
        assignment = [];
        maxCost = NaN;
    else
        maxCost = prctile(valid_D, threshold);  % note: 0.1 = 0.1 percentile

        % fallback if still weird
        if isnan(maxCost) || maxCost <= 0
            maxCost = max(valid_D);  % worst-case fallback
        end
    
        assignment = matchpairs(D, maxCost);
    end

    num_matches = size(assignment,1);
end