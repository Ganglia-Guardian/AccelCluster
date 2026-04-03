close all; clear; clc;

% Get full path of current file
steamlinedFilePath = mfilename('fullpath');

% Get folder path of pipeline
[currentFolder, ~, ~] = fileparts(steamlinedFilePath);
[parentFolder, ~, ~] = fileparts(currentFolder);
disp(['Full path: ', steamlinedFilePath]);
disp(['Folder only: ', parentFolder]);

% go to folder with raw csv files to process
origin = parentFolder; % added 6/10/2025 by Hadent for easier implementation ( NO NEED TO CHANGE )
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Online')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline\Clustering Utilities')))

%% Load files
f = dir('*.mat');

importedmat = struct('name', {}, 'mat', {});
for k = 1:numel(f)
    a = load(f(k).name);
    importedmat(k).name = f(k).name;
    importedmat(k).mat = a;
end

%% Display contents
for i = 1:numel(importedmat)
    fprintf('%d: %s\n', i, importedmat(i).name);
end

%% Choose reference library
list = input('Select reference library index: ');
matchinglibrary = importedmat(list).mat.Library;

figure;
imagesc(matchinglibrary.exemplars);
title('Reference Library Exemplars');
yticks(1:size(matchinglibrary.exemplars, 1)); yticklabels(1:size(matchinglibrary.exemplars, 1));
colorbar;

%% Initialize results
results = struct;

%% Loop through all other datasets
for z = 1:numel(importedmat)

    if z == list
        continue;
    end

    fprintf('\nMatching file %d...\n', z);

    testlibrary = importedmat(z).mat.Library;

    ref_ex = matchinglibrary.exemplars;
    test_ex = testlibrary.exemplars;

    num_ref = size(ref_ex, 1);
    num_test = size(test_ex, 1);

    %% Step 1: Build distance matrix (EMD)
    D = zeros(num_ref, num_test);

    for i = 1:num_ref
        for j = 1:num_test
            % D(i,j) = emd(ref_ex(i,:), test_ex(j,:), ...
            %     [1 11;12 22;23 28;29 30]);
            groups = [1 11;12 22;23 28;29 30];

            total_dist = 0;
            
            for g = 1:size(groups,1)
                cols = groups(g,1):groups(g,2);
            
                h1 = ref_ex(i, cols);
                h2 = test_ex(j, cols);
            
                % Build local ground distance (1D bins)
                num_bins = length(h1);
                bins = [(1:num_bins)' (1:num_bins)']; % or just positions
                
                d = emd(h1, h2, bins);
                if isnan(d)
                    disp(sum(h1) )
                    disp(sum(h2) )
                end
            
                total_dist = total_dist + d;
            end
            
            D(i,j) = total_dist;
        end
    end

    %% Step 2: Apply Hungarian matching with threshold

    % Choose threshold (tune this!)
    maxCost = prctile(D(:), .1);

    [assignment, cost] = matchpairs(D, maxCost);

    % assignment = [ref_idx, test_idx]

    %% Store results
    results(z).assignment = assignment;
    results(z).cost = cost;
    results(z).D = D;
    
    results(z).ref_name = importedmat(list).name;
    results(z).test_name = importedmat(z).name;
    
    %% Extract matched indices
    ref_ids = assignment(:,1);
    test_ids = assignment(:,2);

    all_ref_ids = 1:num_ref;
    all_test_ids = 1:num_test;
    unmatched_ref = setdiff(all_ref_ids, ref_ids);
    unmatched_test = setdiff(all_test_ids, test_ids);

    results(z).unmatched.ref = unmatched_ref;
    results(z).unmatched.test = unmatched_test;

    match_costs = zeros(size(ref_ids));

    for k = 1:length(ref_ids)
        match_costs(k) = D(ref_ids(k), test_ids(k));
    end
    %% Sort by similarity
    [sorted_costs, sort_idx] = sort(match_costs, 'ascend');

    ref_ids = ref_ids(sort_idx);
    test_ids = test_ids(sort_idx);
    %% Plot results
    figure;
    
    ref_name = importedmat(list).name;
    test_name = importedmat(z).name;
    
    num_matches = size(assignment, 1);
    sgtitle(['Matching Results | Matches: ', num2str(num_matches)]);

    num_ref = size(ref_ex, 1);
    num_test = size(test_ex, 1);
    
    subplot(1,2,1);
    data_matrix = ref_ex(ref_ids,:);
    imagesc(data_matrix);
    
    yticks(1:length(ref_ids));
    yticklabels(ref_ids);
    
    ylabel('Reference Cluster ID');
    xlabel('Features');
    
    title({ ...
        'Matched Reference Clusters', ...
        ref_name, ...
        ['Matches: ', num2str(num_matches), ' / ', num2str(num_ref), ' total'] ...
    });
    
    colorbar;
    
    subplot(1,2,2);
    data_matrix = test_ex(test_ids,:);
    imagesc(data_matrix);
    
    yticks(1:length(test_ids));
    yticklabels(test_ids);
    
    ylabel('Test Cluster ID');
    xlabel('Features');
    
    title({ ...
        'Matched Test Clusters', ...
        test_name, ...
        ['Matches: ', num2str(num_matches), ' / ', num2str(num_test), ' total'] ...
    });
    
    colorbar;

end

%% Optional: Find common clusters across datasets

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


%% Plot matched common clusters across all libraries side-by-side

numDatasets = numel(importedmat);

% Count how many non-reference datasets11
otherDatasets = setdiff(1:numDatasets, list);
numPlots = length(otherDatasets) + 1; % reference + others

figure;

plotIdx = 1;

% ---- Get reference clusters ----
subplot(1, numPlots, plotIdx);
data_matrix = matchinglibrary.exemplars(common_ref_clusters,:);
imagesc(data_matrix);

yticks(1:length(common_ref_clusters));
yticklabels(common_ref_clusters);

title({'Reference', importedmat(list).name}, 'Interpreter','none');
xlabel('Features');
ylabel('Cluster ID');
colorbar;

plotIdx = plotIdx + 1;

% ---- Loop through each dataset ----
%for z = 1:numDatasets%

%    if z == list
%        continue;
%    end

%    assignment = results(z).assignment;
%    if isempty(assignment)
%        continue;
%    end

%    ref_ids = assignment(:,1);
%    test_ids = assignment(:,2);

    % Find matches corresponding to common clusters
%    [isCommon, idx] = ismember(ref_ids, common_ref_clusters);

%    common_ref_ids = ref_ids(isCommon);
%    matched_test_ids = test_ids(isCommon);

    % Sort to align with reference ordering
%    [~, sortIdx] = ismember(common_ref_clusters, common_ref_ids);
%    matched_test_ids_sorted = matched_test_ids(sortIdx);

    % Plot
%    subplot(1, numPlots, plotIdx);

%    test_ex = importedmat(z).mat.Library.exemplars;

%    data_matrix = test_ex(matched_test_ids_sorted,:);
%    imagesc(data_matrix);

%    yticks(1:length(common_ref_clusters));
%    yticklabels(common_ref_clusters);

%    title({ ...
%        'Matched', ...
%        importedmat(z).name ...
%    }, 'Interpreter','none');

%    xlabel('Features');
%    ylabel('Cluster ID');
%    colorbar;

%    plotIdx = plotIdx + 1;
%end

