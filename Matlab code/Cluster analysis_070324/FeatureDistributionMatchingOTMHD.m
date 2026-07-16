function [groups, D] = FeatureDistributionMatchingOTMHD(dimDatasets, stitched, test, thresh)
if nargin == 0
    close all; clear;
end
clc;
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
% EMD distance threshold. Two clusters are considered "linked" (i.e. an
% edge is drawn between them in the matching graph) whenever their EMD
% distance is <= threshold. This plays the same role as maxCost did in
% the old Hungarian version, but here it is NOT a uniqueness constraint
% -- a single cluster may link to many clusters on the other side.

threshold = 0.02;
if nargin >= 4
    threshold = thresh;
end

%% Load hard histogram bins
S = load('hardHistNew_Modified.mat');
hardHist = S.ModifiedHardHist;
clear S

%% Load CSV files and build cluster structures
if nargin >= 1
    datasets = dimDatasets;
else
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
end
%% Display files
for i = 1:numel(datasets)
    fprintf('%d: %s\n', i, datasets(i).name);
end

%% Choose reference dataset
if nargin >= 2
    list = stitched
else
    list = input('Select reference dataset index: ');
    
end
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

% Pre-compute idx1/idx2 for EMD in the same format as runDistanceSim
idx2 = cumsum(cluster_feature_sizes);
idx1 = [1, idx2(1:end-1) + 1];
emd_feature_ranges = [idx1' idx2'];   % Nx2: [start end] per feature

%% Helper: build histogram vector from samples
buildHistFromSamples = @(X) buildHistFromSamplesLocal(X, hardHist);

numDatasets = numel(datasets);
results     = struct;

%% =========================================================================
%% Main loop
%% =========================================================================
for z = 1:numDatasets

    if z == list
        continue;
    end
    if nargin >= 3 && z ~= test
        continue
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

    %% Compute distance matrix D(ref x test) via EMD --------------------------
    D = zeros(num_ref, num_test);
    fprintf('Computing EMD distance matrix (%d x %d)...\n', num_ref, num_test);
    tic
    for i = 1:num_ref
        for j = 1:num_test
            D(i,j) = computeEMDDist(ref_hists{i}, test_hists{j}, emd_feature_ranges);
        end
    end
    fprintf('EMD distance matrix done in %.2f s\n', toc);

    %% -------------------------------------------------------------------------
    %% MANY-TO-MANY MATCHING (threshold-based bipartite connectivity)
    %% -------------------------------------------------------------------------
    % Two clusters are linked if D(i,j) <= threshold. No uniqueness
    % constraint is imposed (unlike Hungarian/matchpairs), so a single
    % cluster can link to several clusters on the other side. We then
    % group linked clusters via connected components of this bipartite
    % graph. This works symmetrically -- it does not assume the
    % reference set is the coarser (fewer-cluster) or finer
    % (more-cluster) side.

    A = D <= threshold;   % num_ref x num_test logical adjacency

    refNames  = arrayfun(@(i) sprintf('R%d', i), 1:num_ref,  'UniformOutput', false);
    testNames = arrayfun(@(j) sprintf('T%d', j), 1:num_test, 'UniformOutput', false);
    allNodes  = [refNames, testNames];

    [ri, tj] = find(A);
    s_nodes = refNames(ri);
    t_nodes = testNames(tj);

    % graph(s,t,weights,names) -- weights are unused here (set to 1) but
    % MUST be supplied as a numeric vector; NodeNames only works as the
    % 4th argument, not the 3rd.
    edgeWeights = ones(numel(s_nodes), 1);
    G = graph(s_nodes, t_nodes, edgeWeights, allNodes);   % isolated nodes kept via NodeNames
    compIdx = conncomp(G);
    numComps = max(compIdx);

    groups = struct('ref_ids', {}, 'test_ids', {}, 'type', {}, 'mean_similarity', {});
    % Return only the reference groups
    refGroups = {};
    
    for g = 1:numComps
        nodesInComp = allNodes(compIdx == g);
    
        % Keep only reference nodes
        isRef = startsWith(nodesInComp,'R');
        refIds = cellfun(@(x) str2double(x(2:end)), nodesInComp(isRef));
    
        % Only keep groups containing more than one reference cluster
        if numel(refIds) > 1
            refGroups{end+1} = sort(refIds);
        end
    end
    for g = 1:numComps
        nodesInComp = allNodes(compIdx == g);
        isRefNode   = startsWith(nodesInComp, 'R');
        refIdsG  = cellfun(@(s) str2double(s(2:end)), nodesInComp(isRefNode));
        testIdsG = cellfun(@(s) str2double(s(2:end)), nodesInComp(~isRefNode));

        if isempty(refIdsG) || isempty(testIdsG)
            if ~isempty(refIdsG)
                groups(end+1) = struct('ref_ids', refIdsG, 'test_ids', [], ...
                    'type', 'unmatched-ref', 'mean_similarity', NaN); %#ok<SAGROW>
            else
                groups(end+1) = struct('ref_ids', [], 'test_ids', testIdsG, ...
                    'type', 'unmatched-test', 'mean_similarity', NaN); %#ok<SAGROW>
            end
            continue;
        end

        pairDists = D(refIdsG, testIdsG);
        meanSim = mean(exp(-pairDists(:)));

        if numel(refIdsG)==1 && numel(testIdsG)==1
            type = 'one-to-one';
        elseif numel(refIdsG)==1 && numel(testIdsG)>1
            type = 'split (1 ref -> N test)';
        elseif numel(refIdsG)>1 && numel(testIdsG)==1
            type = 'merge (N ref -> 1 test)';
        else
            type = 'complex (M ref <-> N test)';
        end

        groups(end+1) = struct('ref_ids', refIdsG, 'test_ids', testIdsG, ...
            'type', type, 'mean_similarity', meanSim); %#ok<SAGROW>
    end

    results(z).groups = groups;
    results(z).D      = D;
    results(z).A      = A;

    %% Print grouped match table ------------------------------------------------
    fprintf('\n--- Many-to-Many Cluster Groups (threshold = %.2f) ---\n', threshold);
    fprintf('  %-28s | %-16s | %-16s | %-10s\n', 'Type', 'Ref Clusters', 'Test Clusters', 'Avg Sim %%');
    fprintf('  %s\n', repmat('-', 1, 80));
    for g = 1:numel(groups)
        grp = groups(g);
        refStr  = mat2str(grp.ref_ids);
        testStr = mat2str(grp.test_ids);
        if isnan(grp.mean_similarity)
            simStr = '--';
        else
            simStr = sprintf('%.1f', grp.mean_similarity*100);
        end
        fprintf('  %-28s | %-16s | %-16s | %-10s\n', grp.type, refStr, testStr, simStr);
    end

    unmatched_ref_ct  = sum(strcmp({groups.type}, 'unmatched-ref'));
    unmatched_test_ct = sum(strcmp({groups.type}, 'unmatched-test'));
    if unmatched_ref_ct > 0
        fprintf('\n  %d reference cluster(s) had no match within threshold.\n', unmatched_ref_ct);
    end
    if unmatched_test_ct > 0
        fprintf('  %d test cluster(s) had no match within threshold.\n', unmatched_test_ct);
    end

    %% -------------------------------------------------------------------------
    %% BIPARTITE MATCHING PLOT
    %% -------------------------------------------------------------------------
    plotBipartiteMatching(D, threshold, groups, matchinglibrary.name, datasets(z).name);

end  % end dataset loop

%% =========================================================================
%% Cross-dataset summary
%% =========================================================================

common_ref_clusters = [];
first = true;

for z = 1:numel(results)
    if isempty(fieldnames(results(z))) || ~isfield(results(z), 'groups') || isempty(results(z).groups)
        continue;
    end
    matchedMask   = ~strcmp({results(z).groups.type}, 'unmatched-ref');
    matched_ref_ids = unique([results(z).groups(matchedMask).ref_ids]);
    if first
        common_ref_clusters = matched_ref_ids;
        first = false;
    else
        common_ref_clusters = intersect(common_ref_clusters, matched_ref_ids);
    end
end

fprintf('\n========================================================\n');
fprintf('Reference clusters matched (any grouping) in EVERY dataset:\n');
disp(common_ref_clusters);

fprintf('Per-dataset average similarity for those common ref clusters:\n');
for z = 1:numel(results)
    if isempty(fieldnames(results(z))) || ~isfield(results(z), 'groups') || isempty(results(z).groups)
        continue;
    end
    grp = results(z).groups;
    sims = [];
    for g = 1:numel(grp)
        if any(ismember(grp(g).ref_ids, common_ref_clusters)) && ~isnan(grp(g).mean_similarity)
            sims(end+1) = grp(g).mean_similarity; %#ok<AGROW>
        end
    end
    if ~isempty(sims)
        fprintf('  %s: avg similarity = %.1f%%\n', datasets(z).name, mean(sims)*100);
    end
end

fprintf('\nSplit / Merge Summary (all datasets):\n');
fprintf('  %-30s | %-28s | %-16s | %-16s\n', 'File', 'Type', 'Ref Clusters', 'Test Clusters');
fprintf('  %s\n', repmat('-', 1, 100));
for z = 1:numel(results)
    if isempty(fieldnames(results(z))) || ~isfield(results(z), 'groups') || isempty(results(z).groups)
        continue;
    end
    grp = results(z).groups;
    for g = 1:numel(grp)
        if strcmp(grp(g).type,'one-to-one') || startsWith(grp(g).type,'unmatched')
            continue; % only show interesting split/merge/complex groups here
        end
        fprintf('  %-30s | %-28s | %-16s | %-16s\n', datasets(z).name, grp(g).type, ...
            mat2str(grp(g).ref_ids), mat2str(grp(g).test_ids));
    end
end


%% =========================================================================
%% Local helper functions
%% =========================================================================

function dist = computeEMDDist(p, q, emd_feature_ranges)
    num_features = size(emd_feature_ranges, 1);
    emd_total = 0;
    for feat = 1:num_features
        idx = emd_feature_ranges(feat,1):emd_feature_ranges(feat,2);
        p_f = p(idx);
        q_f = q(idx);
        n_bins = length(p_f);

        if norm(p_f - q_f) < 1e-12
            d_f = 0;
        else
            d_f = emd(p_f, q_f, [1, n_bins]);
        end

        emd_total = emd_total + d_f;
    end
    dist = emd_total / num_features;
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

function plotBipartiteMatching(D, threshold, groups, refTitle, testTitle)
% Draws a two-column bipartite diagram: reference clusters on the left,
% test clusters on the right. An edge is drawn between ref cluster i and
% test cluster j whenever D(i,j) <= threshold. Edges/nodes belonging to
% the same connected-component group share a color; edge thickness and
% opacity encode similarity (closer clusters = thicker, more opaque
% line). Unmatched clusters are drawn in gray with no edges.
%
% This plot makes split (1 ref -> many test) and merge (many ref -> 1
% test) groups immediately visible as fan-shaped bundles of same-colored
% edges, rather than forcing every cluster to pick a single partner.

    num_ref  = size(D,1);
    num_test = size(D,2);

    figure('Color','w');
    hold on;

    yRef  = linspace(num_ref, 1,  num_ref);
    yTest = linspace(num_test,1,  num_test);
    xRef  = 1;
    xTest = 2;

    % Only allocate colors for groups that actually get drawn (i.e. have
    % both ref and test members) -- unmatched groups stay gray and
    % should not consume a slot in the color cycle.
    matchedGroupIdx = find(arrayfun(@(g) ~isempty(g.ref_ids) && ~isempty(g.test_ids), groups));
    numMatchedGroups = numel(matchedGroupIdx);

    % distinguishableColors scales to any number of groups without
    % repeating (unlike lines(), which cycles every 7 colors).
    cmap = distinguishableColors(max(numMatchedGroups,1));

    refColor  = repmat([0.6 0.6 0.6], num_ref, 1);
    testColor = repmat([0.6 0.6 0.6], num_test, 1);

    % Draw edges first so nodes render on top
    for gi = 1:numMatchedGroups
        g   = matchedGroupIdx(gi);
        grp = groups(g);
        col = cmap(gi,:);
        for ii = grp.ref_ids
            refColor(ii,:) = col;
            for jj = grp.test_ids
                if D(ii,jj) <= threshold
                    sim = exp(-D(ii,jj));
                    lw  = 0.5 + 2*sim;
                    % 4-element Color = [R G B alpha]; supported for
                    % line objects in modern MATLAB. Drop the alpha
                    % element if your version errors on this.
                    plot([xRef xTest], [yRef(ii) yTest(jj)], '-', ...
                        'Color', [col, 0.3+0.6*sim], 'LineWidth', lw);
                end
            end
        end
        for jj = grp.test_ids
            testColor(jj,:) = col;
        end
    end

    scatter(repmat(xRef, num_ref,1),  yRef,  220, refColor,  'filled', ...
        'MarkerEdgeColor','k');
    scatter(repmat(xTest,num_test,1), yTest, 220, testColor, 'filled', ...
        'MarkerEdgeColor','k');

    for i = 1:num_ref
        text(xRef-0.15, yRef(i), sprintf('R%d', i), ...
            'HorizontalAlignment','right','FontSize',9);
    end
    for j = 1:num_test
        text(xTest+0.15, yTest(j), sprintf('T%d', j), ...
            'HorizontalAlignment','left','FontSize',9);
    end

    xlim([0 3]);
    ylim([0 max(num_ref,num_test)+1]);
    set(gca,'XTick',[xRef xTest],'XTickLabel',{refTitle, testTitle}, ...
        'YTick',[],'TickLabelInterpreter','none');
    title(sprintf('Cluster Matching (threshold = %.5f)', threshold), 'Interpreter','none');
    box on;
    hold off;
end

function colors = distinguishableColors(n)
% Generates n visually distinct colors by spacing hues evenly around
% the HSV color wheel, avoiding the 7-color repeat limit of lines().
    hues = linspace(0, 1, n+1);
    hues(end) = []; % avoid hue=0 and hue=1 being identical
    colors = hsv2rgb([hues(:), 0.85*ones(n,1), 0.85*ones(n,1)]);
end

end