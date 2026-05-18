close all; clear; clc;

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

%% Load hard histogram bins
load('hardHistNew.mat'); % loads variable "hardHist"
hardHist = hardHistNew;
clear hardHistNew;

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

    datasets(k).name = f(k).name;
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

ends = cumsum(cluster_feature_sizes);
starts = ends - cluster_feature_sizes + 1;
cluster_space_bins = [starts' ends'];

%% Helper function
buildHistFromSamples = @(X) buildHistFromSamplesLocal(X, hardHist);

numDatasets = numel(datasets);
results = struct;

%% Loop through datasets
for z = 1:numDatasets

    if z == list
        continue;
    end

    fprintf('\nMatching file %d: %s\n', z, datasets(z).name);

    testlibrary = datasets(z);

    ref_clusters = matchinglibrary.clusters;
    test_clusters = testlibrary.clusters;

    num_ref = numel(ref_clusters);
    num_test = numel(test_clusters);

    %% Build histograms
    ref_hists = cell(num_ref,1);
    for i = 1:num_ref
        ref_hists{i} = buildHistFromSamples(ref_clusters{1,i});
    end

    test_hists = cell(num_test,1);
    for j = 1:num_test
        test_hists{j} = buildHistFromSamples(test_clusters{1,j});
    end

    %% Compute EMD distance matrix
    D = zeros(num_ref, num_test);

    for i = 1:num_ref
        for j = 1:num_test
            D(i,j) = emd(ref_hists{i}, test_hists{j}, cluster_space_bins);
        end
    end

    %% Hungarian matching
    maxCost = prctile(D(:), 10); % you can tune this
    [assignment, cost] = matchpairs(D, maxCost);

    results(z).assignment = assignment;
    results(z).cost = cost;
    results(z).D = D;

    %% Plot matched clusters
    ref_ids = assignment(:,1);
    test_ids = assignment(:,2);

    figure;
    num_matches = size(assignment, 1);
    sgtitle(['Matching Results | Matches: ', num2str(num_matches)]);

    % Reference
    subplot(1,2,1);
    data_matrix = zeros(length(ref_ids), length(ref_hists{1}));

    for i = 1:length(ref_ids)
        data_matrix(i,:) = ref_hists{ref_ids(i)};
    end

    imagesc(data_matrix);
    yticks(1:length(ref_ids));
    yticklabels(ref_ids);
    title(['Reference: ', matchinglibrary.name], 'Interpreter','none');
    xlabel('Bins');
    ylabel('Cluster ID');
    colorbar;

    % Test
    subplot(1,2,2);
    data_matrix = zeros(length(test_ids), length(test_hists{1}));

    for i = 1:length(test_ids)
        data_matrix(i,:) = test_hists{test_ids(i)};
    end

    imagesc(data_matrix);
    yticks(1:length(test_ids));
    yticklabels(test_ids);
    title(['Test: ', datasets(z).name], 'Interpreter','none');
    xlabel('Bins');
    ylabel('Cluster ID');
    colorbar;

end

%% Find common reference clusters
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

%% Helper function
function hist_vec = buildHistFromSamplesLocal(X, hardHist)

    hist_list = [];

    for f = 1:4
        values = X(:, f);
        edges = hardHist{f};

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