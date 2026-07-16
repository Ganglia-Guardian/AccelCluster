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

%%
threshold = 0.025;

%%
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

for i = 1:numel(datasets)
    fprintf('%d: %s\n', i, datasets(i).name);
end

stitched = input('Select Stitched dataset index: ');
largeof = input('Select Open Field dataset index: ');
hight = input('Select High Tier dataset index: ');


[largeof_groups, lofD] = FeatureDistributionMatchingOTMHD(datasets, stitched, largeof, threshold);
[hight_groups, htaD] = FeatureDistributionMatchingOTMHD(datasets, stitched, hight, threshold);

Unknown = [];
Unorganized = [];
Shared = [];
High_Tier = [];
Open_Field = [];

% Find unknown first to remove them
to_remove = [];
lof_unmatched = [];
for i = 1:numel(largeof_groups)
    lof_group = largeof_groups(i).ref_ids;
    if numel(lof_group) == 1
        if numel(largeof_groups(i).test_ids) == 0
            lof_unmatched(end+1) = lof_group;
            to_remove(end+1) = i;
        end
    elseif numel(lof_group) == 0
        to_remove(end+1) = i;
    end
end
largeof_groups(to_remove) = [];

to_remove = [];
for i = 1:numel(hight_groups)
    hta_group = hight_groups(i).ref_ids;
    if numel(hta_group) == 1
        if numel(hight_groups(i).test_ids) == 0
            % If unmatched in both lof and hta then it is unknown. 
            if ismember(hta_group, lof_unmatched)
                Unknown(end+1) = hta_group;
            end
            
            to_remove(end+1) = i;
        end
    elseif numel(hta_group) == 0
        to_remove(end+1) = i;
    end
end
hight_groups(to_remove) = [];


% Only matches remain in both group structs
lof_matched = [largeof_groups(:).ref_ids];
hta_matched = [hight_groups(:).ref_ids];

% if no match in hight but there is match in open then it is Open Field
% category
skip = [];
for i = 1:numel(lof_matched)
    if ~ismember(lof_matched(i), hta_matched)
        Open_Field(end+1) = lof_matched(i);
        skip(end+1) = lof_matched(i);

    end
end

for i = 1:numel(hta_matched)
    if ~ismember(hta_matched(i), lof_matched)
        High_Tier(end+1) = hta_matched(i);
        skip(end+1) = hta_matched(i);

    end
end


disp("Open Field: ")
printList(Open_Field)
disp("High Tier: ")
printList(High_Tier)
disp("Unknown: ")
printList(Unknown)




function printList(v)
%PRINTLIST Print a vector in the format [a, b, c, d]

    fprintf('[');

    for i = 1:numel(v)
        if i > 1
            fprintf(', ');
        end
        fprintf('%g', v(i));
    end

    fprintf(']\n');
end


