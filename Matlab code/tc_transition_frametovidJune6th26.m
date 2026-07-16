function tc_transition_frametovidJune6th26(origin, target_transitions)
% target_transitions: cell array where each element is a vector of cluster IDs
% Example: target_transitions = {[1 2 4], [3 1], [2 4 1 3]}
%          finds 1->2->4, 3->1, and 2->4->1->3 transitions
%
% A transition [1 2 4] matches sequences like: 1,1,1,2,2,2,4,4,4
% Minimum transition length is 2 clusters.

close all;
%clc;

addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Online')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline\Clustering Utilities')))
addpath(genpath(fileparts(pwd)));

%% Load required data
if exist('AccTrunc34trunc.mat', 'file')
    fprintf('Loading session file from expected Results/test1 directory\n');
    load('AccTrunc34trunc.mat', 'pairedextractedacced', 'fileid');
else
    error('Could not find AccTrunc34trunc.mat in current directory');
end

if exist('./Results/test1/session_1_out.mat', 'file')
    fprintf('Loading session file from expected Results/test1 directory\n');
    load('./Results/test1/session_1_out.mat', 'Clusters', 'Library');
else
    error('Could not find session_1_out.mat in dedicated subdirectory');
end

%% Account for Cam frame loss
[pairedextractedacced] = FrameLossPulseTimeJT(pairedextractedacced);

%% Pair Cluster label with Motion Data
[AccTrunc34trunc] = Cluster2MotionJT2(pairedextractedacced, fileid, Clusters);
save('AccTrunc34trunc');

%% Setup directories
workingDir = ('./tc_aviimages');
if ~exist(workingDir)
    disp('No trackcrop images found.')
    return;
end

vidDir = ('./tc_TransitionVideoAnalysis/');
if ~exist(vidDir)
    mkdir(vidDir);
end

disp('Working on clustering trackcrop video...')
[imageNames] = imageNamesJT(workingDir);

%% Parameters
winsize      = 60;
motionfreq   = 200;
framerate    = 5;
framerateori = 30;
framewin     = [5 5];
beforeframe  = framewin(1);
afterframe   = framewin(2);

%% Validate target_transitions input
% Accept either a cell array or a numeric matrix (converted to cell)
if isnumeric(target_transitions)
    % Convert each row of matrix to a cell element (all same length)
    temp = target_transitions;
    target_transitions = cell(size(temp,1), 1);
    for t = 1:size(temp,1)
        target_transitions{t} = temp(t,:);
    end
end

if ~iscell(target_transitions)
    error('target_transitions must be a cell array or numeric matrix.');
end

% Validate each transition has at least 2 clusters and no repeated neighbors
for t = 1:length(target_transitions)
    trans = target_transitions{t};
    if length(trans) < 2
        error('Transition %d has fewer than 2 clusters. Minimum length is 2.', t);
    end
    for k = 1:length(trans)-1
        if trans(k) == trans(k+1)
            error('Transition %d has the same cluster (%d) listed consecutively at positions %d and %d. Each step must be a different cluster.', ...
                t, trans(k), k, k+1);
        end
    end
end

%% Build clusterposition and clusteressence
clusterposition = [];
clusterposition(:,1) = AccTrunc34trunc(:,2);
clusterposition(:,2) = AccTrunc34trunc(:,4);
clusterposition(clusterposition(:,1) == 0, :) = [];

step = ceil(winsize / motionfreq * framerateori);
k = 1;
clusteressence = zeros(ceil(length(clusterposition)/step) + 1, 2);
for i = 1:step:length(clusterposition)
    clusteressence(k,1) = clusterposition(i,1);
    clusteressence(k,2) = clusterposition(i,2);
    k = k + 1;
end
clusteressence = clusteressence(1:k-1, :);

%% Run-length encode the cluster sequence
labels = clusteressence(:,2);
frames = clusteressence(:,1);

run_labels       = [];
run_start_frames = [];
run_end_frames   = [];

i = 1;
while i <= length(labels)
    current_label = labels(i);
    j = i;
    while j <= length(labels) && labels(j) == current_label
        j = j + 1;
    end
    run_labels(end+1,1)       = current_label;
    run_start_frames(end+1,1) = frames(i);
    run_end_frames(end+1,1)   = frames(j-1);
    i = j;
end

fprintf('Found %d cluster runs in the session.\n', length(run_labels));

%% Search for each requested transition and build videos
num_transitions = length(target_transitions);

for t = 1:num_transitions
    trans     = target_transitions{t};
    trans_len = length(trans);

    % Build a human-readable label e.g. "1-2-4"
    trans_label = strjoin(arrayfun(@num2str, trans, 'UniformOutput', false), '-');
    fprintf('\n--- Searching for transition %s ---\n', trans_label);

    if trans_len > length(run_labels)
        fprintf('  Transition length (%d) exceeds number of runs (%d). Skipping.\n', ...
            trans_len, length(run_labels));
        continue;
    end

    %% Slide a window of length trans_len over the run sequence
    transition_hits = []; % rows: [anchor_frame, run_index_of_first_match]

    for r = 1:(length(run_labels) - trans_len + 1)
        window = run_labels(r : r + trans_len - 1);
        if isequal(window(:)', trans(:)')
            % Full-span frame range: first frame of first cluster -> last frame of last cluster
            span_start_frame = run_start_frames(r);
            span_end_frame   = run_end_frames(r + trans_len - 1);
    
            transition_hits(end+1, 1) = span_start_frame;
            transition_hits(end,   2) = span_end_frame;
            transition_hits(end,   3) = r;
    
            log_parts = cell(1, trans_len);
            for s = 1:trans_len
                log_parts{s} = sprintf('C%d[%d-%d]', ...
                    run_labels(r+s-1), run_start_frames(r+s-1), run_end_frames(r+s-1));
            end
            fprintf('  Hit at run %d: %s\n', r, strjoin(log_parts, ' -> '));
        end
    end

    if isempty(transition_hits)
        fprintf('  No instances of transition %s found. Skipping.\n', trans_label);
        continue;
    end

    fprintf('  Found %d instance(s).\n', size(transition_hits, 1));

    %% Output folder for this transition
    trans_vid_dir = fullfile('tc_TransitionVideoAnalysis', trans_label);
    if ~exist(trans_vid_dir, 'dir')
        mkdir(trans_vid_dir);
    else
        fprintf('  Transition %s Already Exists. Skipping.\n', trans_label);
        continue;
    end

    %% Write one clip per hit
    filecount      = 1;
    temp_avi_paths = {};

    for h = 1:size(transition_hits, 1)
        span_start_frame = transition_hits(h, 1);
        span_end_frame   = transition_hits(h, 2);
        filename = sprintf('tc_trans%s_hit%d.avi', trans_label, filecount);
        full_out_path = fullfile(trans_vid_dir, filename);
    
        frame_before = ceil(beforeframe * winsize / motionfreq * framerate); % optional padding
        frame_after  = ceil(afterframe  * winsize / motionfreq * framerate); % optional padding
        start_frame  = max(1, span_start_frame - frame_before);
        end_frame    = min(length(imageNames), span_end_frame + frame_after);
    
        if start_frame > length(imageNames)
            warning('Hit %d for %s: start frame %d exceeds imageNames length. Skipping.', ...
                h, trans_label, start_frame);
            continue;
        end
    
        outputVideo           = VideoWriter(full_out_path);
        outputVideo.FrameRate = framerate;
        open(outputVideo);
    
        for ii = start_frame:end_frame
            img = imread(fullfile(workingDir, imageNames{ii}));
            writeVideo(outputVideo, img);
        end
        close(outputVideo);
    
        fileInfo = dir(full_out_path);
        if isempty(fileInfo) || fileInfo.bytes == 0
            warning('Empty video for hit %d of %s. Deleting.', h, trans_label);
            delete(full_out_path);
        else
            temp_avi_paths{end+1} = full_out_path;
            filecount = filecount + 1;
        end
    end

    %% Stitch all clips into one combined movie for this transition
    if isempty(temp_avi_paths)
        fprintf('  No valid clips to stitch for transition %s.\n', trans_label);
        continue;
    end

    combined_name = sprintf('tc_ClusterMovie_%s.avi', trans_label);
    combined_path = fullfile(trans_vid_dir, combined_name);
    combined_vid  = VideoWriter(combined_path);
    combined_vid.FrameRate = framerate;
    open(combined_vid);

    for c = 1:length(temp_avi_paths)
        reader = VideoReader(temp_avi_paths{c});
        while hasFrame(reader)
            writeVideo(combined_vid, im2frame(readFrame(reader)));
        end
    end
    close(combined_vid);

    fprintf('  Combined movie saved to: %s\n', combined_path);
end

disp('Success! Transition movies are finished!');