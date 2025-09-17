% This script assumes 'sorted_triplet_matrix' is loaded in workspace

if ~exist('sorted_triplet_matrix', 'var')
    error('sorted_triplet_matrix not found in workspace. Run the main script with option 3 first.');
end

if ~exist('top_labels', 'var')
    error('top_labels not found in workspace. Run the main script with option 3 first.');
end

% Parse the most frequent triplet string, e.g., '8→22→8'
most_frequent = top_labels(1);  % or any other top_labels(i)
parts = split(most_frequent, "→");
incoming = str2double(parts(1));
reference = str2double(parts(2));
outgoing = str2double(parts(3));

% Find matching rows in sorted_triplet_matrix
mask = sorted_triplet_matrix(:,2) == incoming & ...
       sorted_triplet_matrix(:,3) == reference & ...
       sorted_triplet_matrix(:,4) == outgoing;

% Extract matching timestamps
most_frequent_timestamps = sorted_triplet_matrix(mask, 1);

