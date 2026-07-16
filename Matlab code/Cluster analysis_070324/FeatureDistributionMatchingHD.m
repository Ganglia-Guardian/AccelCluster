close all; 
clear; clc;

%% Add paths
steamlinedFilePath = mfilename('fullpath');

[currentFolder, ~, ~] = fileparts(steamlinedFilePath);
[baseParentFolder, ~, ~] = fileparts(currentFolder);
[parentFolder, ~, ~] = fileparts(baseParentFolder);

disp(['Full path: ', steamlinedFilePath]);
disp(['Folder only: ', parentFolder]);

origin = parentFolder;
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Online')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Online\Clustering Utilities')))
%% Constant
threshold = 0.7;

%% Load hard histogram bins
load('hardHistNew_Modified.mat');
hardHist = ModifiedHardHist;
clear ModifiedHardHist

%% Load CSV files and build cluster structures
f = dir('*.csv');

datasets = struct('name', {}, 'clusters', {});

for k = 1:numel(f)
    T = readtable(f(k).name);

    cluster_ids = unique(T.Cluster);
    clusters = cell(1, numel(cluster_ids));

    for i = 1:numel(cluster_ids)
        idx = T.Cluster == cluster_ids(i);

        X = [
            T.anterior_posterior_x_accel(idx), ...
            T.dorsal_ventral_y_accel(idx), ...
            T.y_gyro(idx), ...
            T.TotAccelBA(idx)
        ];

        clusters{i} = X;
    end

    datasets(k).name     = f(k).name;
    datasets(k).clusters = clusters;
end

%% Display files
for i = 1:numel(datasets)
    fprintf('%d: %s\n', i, datasets(i).name);
end

%% Choose reference dataset
list = input('Select reference dataset index: ');
matchinglibrary = datasets(list);

%% Visualize reference clusters (optional)
figure;
num_ref_clusters = numel(matchinglibrary.clusters);

for i = 1:num_ref_clusters
    subplot(ceil(sqrt(num_ref_clusters)), ceil(sqrt(num_ref_clusters)), i);
    imagesc(matchinglibrary.clusters{1,i});
    title(sprintf('Ref %d', i));
end

%% Histogram configuration (fixed bins)
cluster_feature_sizes = [11, 11, 6, 2];

ends   = cumsum(cluster_feature_sizes);
starts = ends - cluster_feature_sizes + 1;
cluster_space_bins = [starts' ends'];

%% Helper: build histogram vector from samples
buildHistFromSamples = @(X) buildHistFromSamplesLocal(X, hardHist);

%% Split/merge detection tuning parameter
% A blended pair is flagged as a split candidate if its distance to a test
% cluster is this much lower than the best single-cluster match.
split_improvement_threshold = 0.15;   % tune to your data

numDatasets = numel(datasets);
results     = struct;

%% =========================================================================
%% Main loop
%% =========================================================================
for z = 1:numDatasets

    if z == list
        continue;
    end

    fprintf('\n========================================================\n');
    fprintf('Matching file %d: %s\n', z, datasets(z).name);
    fprintf('========================================================\n');

    testlibrary = datasets(z);

    ref_clusters  = matchinglibrary.clusters;
    test_clusters = testlibrary.clusters;

    num_ref  = numel(ref_clusters);
    num_test = numel(test_clusters);

    %% Build histograms -------------------------------------------------------
    ref_hists = cell(num_ref, 1);
    for i = 1:num_ref
        ref_hists{i} = buildHistFromSamples(ref_clusters{1,i});
    end

    test_hists = cell(num_test, 1);
    for j = 1:num_test
        test_hists{j} = buildHistFromSamples(test_clusters{1,j});
    end

    %% Bhattacharyya distance helper ------------------------------------------
    bhatt_dist = @(p, q) computeBhattDist(p, q, cluster_space_bins);

    %% Compute distance matrix D(ref x test) ----------------------------------
    D = zeros(num_ref, num_test);
    for i = 1:num_ref
        for j = 1:num_test
            D(i,j) = bhatt_dist(ref_hists{i}, test_hists{j});
        end
    end


    %% -------------------------------------------------------------------------
    %% HUNGARIAN MATCHING (1-to-1 backbone, unchanged from original)
    %% -------------------------------------------------------------------------
    maxCost = prctile(D(:), 0.05);
    maxCost = threshold;
    [assignment, cost] = matchpairs(D, maxCost);

    % Rank matches by ascending distance (best first)
    match_distances = arrayfun(@(m) D(assignment(m,1), assignment(m,2)), ...
                               (1:size(assignment,1))');
    [sorted_distances, sort_idx] = sort(match_distances, 'ascend');
    ranked_assignment = assignment(sort_idx, :);

    results(z).assignment        = ranked_assignment;
    results(z).cost              = cost;
    results(z).D                 = D;
    results(z).match_distances   = sorted_distances;

    %% Print ranked 1-to-1 match table ----------------------------------------
    fprintf('\n--- 1-to-1 Hungarian Matches ---\n');
    fprintf('  Rank | Ref Cluster | Test Cluster | Bhattacharyya Dist | Similarity %%\n');
    fprintf('  -----|-------------|--------------|--------------------|--------------\n');
    for m = 1:size(ranked_assignment, 1)
        ref_id  = ranked_assignment(m, 1);
        test_id = ranked_assignment(m, 2);
        dist    = sorted_distances(m);
        sim_pct = exp(-dist) * 100;
        fprintf('  %4d | %11d | %12d | %18.4f | %11.1f%%\n', ...
            m, ref_id, test_id, dist, sim_pct);
    end

    % Report unmatched clusters
    matched_ref   = ranked_assignment(:,1);
    matched_test  = ranked_assignment(:,2);
    unmatched_ref  = setdiff(1:num_ref,  matched_ref);
    unmatched_test = setdiff(1:num_test, matched_test);

    if ~isempty(unmatched_ref)
        fprintf('\n  Unmatched reference clusters: ');
        fprintf('%d ', unmatched_ref);
        fprintf('\n');
    end
    if ~isempty(unmatched_test)
        fprintf('  Unmatched test clusters:      ');
        fprintf('%d ', unmatched_test);
        fprintf('\n');
    end

    %% -------------------------------------------------------------------------
    %% FIGURES
    %% -------------------------------------------------------------------------

    %% Figure 1: Histogram heatmaps (1-to-1 matches, ranked order) ------------
    ref_ids  = ranked_assignment(:,1);
    test_ids = ranked_assignment(:,2);

    ref_ids_plot  = ref_ids;
    test_ids_plot = test_ids;
    dists_plot    = sorted_distances;

    figure;
    num_matches = size(ranked_assignment, 1);
    sgtitle(['Histogram Matches | ', num2str(num_matches), ' matches'], 'Interpreter', 'tex');

    subplot(1,2,1);
    data_matrix = zeros(length(ref_ids_plot), length(ref_hists{1}));
    for i = 1:length(ref_ids_plot)
        data_matrix(i,:) = ref_hists{ref_ids_plot(i)};
    end
    imagesc(data_matrix);
    yticks(1:length(ref_ids_plot));
    yticklabels(arrayfun(@(r,d) sprintf('(%.1f%%) %d', exp(-d)*100, r), ...
        ref_ids_plot, dists_plot, 'UniformOutput', false));
    title(matchinglibrary.name, 'Interpreter', 'none');
    xlabel('Bins'); ylabel('Cluster'); colorbar;

    subplot(1,2,2);
    data_matrix = zeros(length(test_ids_plot), length(test_hists{1}));
    for i = 1:length(test_ids_plot)
        data_matrix(i,:) = test_hists{test_ids_plot(i)};
    end
    imagesc(data_matrix);
    yticks(1:length(test_ids_plot));
    yticklabels(arrayfun(@(t) sprintf('%d', t), test_ids_plot, 'UniformOutput', false));
    title(datasets(z).name, 'Interpreter', 'none');
    xlabel('Bins'); ylabel('Cluster'); colorbar;

    

end  % end dataset loop

%% =========================================================================
%% Cross-dataset summary
%% =========================================================================

%% Common reference clusters across all datasets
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

fprintf('\n========================================================\n');
fprintf('Common clusters across ALL datasets:\n');
disp(common_ref_clusters);

%% Per-dataset average similarity for common clusters
fprintf('Per-dataset average similarity for common clusters:\n');
for z = 1:numel(results)
    if isempty(results(z).assignment)
        continue;
    end
    asgn = results(z).assignment;
    dists = results(z).match_distances;

    common_mask = ismember(asgn(:,1), common_ref_clusters);
    if any(common_mask)
        avg_sim = mean(exp(-dists(common_mask))) * 100;
        fprintf('  %s: avg similarity = %.1f%%\n', datasets(z).name, avg_sim);
    end
end

%% Summary of ALL split/merge candidates across datasets
fprintf('\nSplit/Merge Candidate Summary (all datasets):\n');
fprintf('  %-30s | %-12s | %-8s | %-8s | %-11s\n', ...
    'File', 'Test Cluster', 'Ref ID1', 'Ref ID2', 'Improvement');
fprintf('  %s\n', repmat('-', 1, 80));

for z = 1:numel(results)
    if isempty(fieldnames(results(z))) || ~isfield(results(z), 'split_candidates')
        continue;
    end
    sc_list = results(z).split_candidates;
    if isempty(sc_list)
        continue;
    end
    fname = datasets(z).name;
    [~, sidx] = sort([sc_list.improvement], 'descend');
    for m = sidx
        sc = sc_list(m);
        fprintf('  %-30s | %-12d | %-8d | %-8d | %-11.4f\n', ...
            fname, sc.test_id, sc.ref_id1, sc.ref_id2, sc.improvement);
    end
end


%% =========================================================================
%% Local helper functions
%% =========================================================================

function dist = computeBhattDist(p, q, cluster_space_bins)
% Compute the mean per-feature Bhattacharyya distance between histograms p and q.
    BC_total = 0;
    for feat = 1:size(cluster_space_bins, 1)
        idx = cluster_space_bins(feat,1):cluster_space_bins(feat,2);
        p_f = p(idx);
        q_f = q(idx);
        BC_f = sum(sqrt(p_f .* q_f));
        BC_f = min(max(BC_f, 1e-10), 1);
        BC_total = BC_total + (-log(BC_f));
    end
    dist = BC_total / size(cluster_space_bins, 1);
end

function hist_vec = buildHistFromSamplesLocal(X, hardHist)
% Build a concatenated normalised histogram vector from raw samples X.
    hist_list = [];
    for f = 1:4
        values = X(:, f);
        edges  = hardHist{f};
        if isempty(values)
            h = zeros(1, length(edges)-1);
        else
            h = histcounts(values, edges);
        end
        if sum(h) > 0
            h = h / sum(h);
        end
        hist_list = [hist_list, h];
    end
    hist_vec = hist_list;
end