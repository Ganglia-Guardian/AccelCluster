function [imageNames]=imageNamesJT(workingDir)

%% Find Video file name

%Find all the JPEG file names in the images folder. Convert the set of image names to a cell array.
imageNames = [];
imageNames = dir(fullfile(workingDir,'*.jpg'));
imageNames = {imageNames.name}';
addpath(genpath(fullfile(workingDir)));