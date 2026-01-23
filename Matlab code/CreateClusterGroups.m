close all; 
clear;
clc;  

%% Setup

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

%% Get from session_1_out

load("session_1_out_open_arena.mat", "Clusters")

getClusterGroups(Clusters.sim, Clusters.idx)
