function [clusterGroups] = getClusterGroups(similarityMatrix, clusterIdx)
    addpath("C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\AccelCluster\Matlab code\Utilities\Offline\Clustering Utilities")
    threshold = 0.02; % FOR TESTING PURPOSES
    %% Reorder sim matrix: 
    % Get the sorted indices (the original row order)
    [clusters_data_sorted, sorted_indices] = sort(clusterIdx);

    % Reorder the similarity matrix
    reordered_matrix = similarityMatrix(sorted_indices, sorted_indices);
    

    %% Average sim matrix
    % clusters_data_sorted: n×1 vector of cluster labels (integers)
    % reordered_matrix: n×n similarity matrix reordered by cluster
    
    % 1. Find unique clusters and how many items per cluster
    [clusters, ~, cluster_indices] = unique(clusters_data_sorted); 
    cluster_counts = accumarray(cluster_indices, 1);
    
    % 2. Initialize final (cluster-by-cluster) matrix
    num_clusters = numel(clusters);
    final_matrix = zeros(num_clusters, num_clusters);
    % 3. Compute average similarity between each cluster pair
    for i = 1:num_clusters
        rows_i = (clusters_data_sorted == clusters(i));
        for j = i:num_clusters  % <-- start from i to avoid double work
            rows_j = (clusters_data_sorted == clusters(j));
    
            submatrix = reordered_matrix(rows_i, rows_j);
            avg_val = mean(submatrix(:), 'omitnan');
    
            % assign to both symmetric positions
            final_matrix(i, j) = avg_val;
            final_matrix(j, i) = avg_val;
        end
    end
    
    %% Dendogram
    [full_linkage_matrix] = create_dendrogram( final_matrix , "Dendrogram" ,0.11 , false, '', threshold );
    answer = 0;
    while answer ~= 1 && answer ~= 2
        
        answer = input("Enter 1 to continue. Enter 2 to change threshold: ");
        if answer == 2
            threshold = input("Enter new threshold: ");
            [full_linkage_matrix] = create_dendrogram( final_matrix , "Dendrogram" ,0.11 , false, '', threshold );
            answer = 0;
            continue;
        end
    end

    %% get groups
    cluster_labels = cluster(full_linkage_matrix, 'cutoff', threshold, 'Criterion', 'distance');
    
    n = size(final_matrix, 1);
    cluster_groups_table = table( ...
        (1:n)', ...          % Cluster indices (1-based)
        cluster_labels, ...  % Assigned group labels
        'VariableNames', {'Cluster', 'Group'} ...
    );
    
    clusterGroups = sortrows(cluster_groups_table, 'Group');
    disp(clusterGroups);
    writetable(clusterGroups, 'cluster_groups_matlab.csv');
    dendogram_information = [threshold, NaN, NaN; full_linkage_matrix];
    writematrix(dendogram_information, 'linkage_matlab.csv');
end

