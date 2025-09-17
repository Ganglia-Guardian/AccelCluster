

% function [clusterframestorage]=MovClustSaveJT(imageNames, AccTrunc34trunc, Library, cluster, framerate, repeats,winsize, framerateori)
function frametovideoJan26th22(origin)
close all; 
clc;  

addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Online')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline\Clustering Utilities')))
addpath(genpath(fileparts(pwd)));

% loads .mat files into the workspace
clear dirLibrarySearch;
%dirLibrarySearch = dir('**/*.mat'); %have to be in cluster folder for this to work
%or libcounter = 1:length(dirLibrarySearch)
%    load(dirLibrarySearch(libcounter).name);
%end

%Hadent - only load what is needed  for speed
if exist('AccTrunc34trunc.mat', 'file')
    fprintf('Loading session file from expected Results/test1 directory\n');
    load('AccTrunc34trunc.mat', 'pairedextractedacced', 'fileid');
else
    error('Could not find AccTrunc34trunc.mat in current directory');
end

%Load
if exist('./Results/test1/session_1_out.mat', 'file')
    fprintf('Loading session file from expected Results/test1 directory\n');
    load('./Results/test1/session_1_out.mat', 'Clusters', 'Library');
else
   error('Could not find session_1_out.mat in dedicated subdirectory');
end

%% Account for Cam frame loss in pulsetime before pairing cluster label with motion data

[pairedextractedacced] = FrameLossPulseTimeJT(pairedextractedacced);

%% Pair Cluster label with Motion Data 
% [AccTrunc34trunc] = ClusterToMotionDataJT(pairedextractedacced,fileid)  %lost segments
[AccTrunc34trunc] = Cluster2MotionJT2(pairedextractedacced,fileid, Clusters);
save('AccTrunc34trunc'); % save this to view videos for individual culsters
%% Go from cluster point to video frame

% Create a temporary working folder to store the image sequence in the experiment folder.
workingDir = ('./aviimages');
if ~exist((workingDir))
    mkdir(workingDir);
end

vidDir = ('./VideoAnalysis/');
if ~exist((vidDir))
    mkdir(vidDir);
end

% have aviimages folder filled
[imageNames]=imageNamesJT(workingDir)


clusteramt = length(Library.clusters);
for movie_cluster = 1:clusteramt
 
    winsize = 60; %data points in a 20 
    motionfreq = 200; %200hz motion
    framerate= 60; %30 frames per sec
    framerateori = 30; %framerate of original movie

    % Display video window size

    framewin=[1 1] %1 1 is good for immediate action
    beforeframe=framewin(:,1); %multiples of winsize
    afterframe=framewin(:,2); %multiples of winsize
    repeats=5;
    framerate=5;
    motionfreq=200;


    % have a workspace with imageNames, AccTrunc34trunc, Library.
    workingDir = './aviimages';

    %
    a=structfun(@(field) length(field),Library);
    rows=ceil(a(3)/8);
    columns=8;
    clusterposition=[]
    clusterposition(:,1)=AccTrunc34trunc(:,2);
    clusterposition(:,2)=AccTrunc34trunc(:,4);
    clusterposition(find(clusterposition(:,1)==0),:)=[];

    %extract frame/cluster every x frames

    %winsize=60;
    %motionfreq=200;
    step=ceil(winsize/motionfreq*framerateori);
    k=1;
    clusteressence(1,1)=clusterposition(1,1);
    clusteressence(1,2)=clusterposition(1,2);

    for i=1:step:length(clusterposition);
            clusteressence(k,1)=clusterposition(i,1);
            clusteressence(k,2)=clusterposition(i,2);
            k=k+1;
    end


    % enter cluster position for each cluster into an array in a cell


    for i=1:a(3,1);
           clusterframecall=find(clusteressence(:,2)==i);
           clusterframe=clusteressence(clusterframecall);
           clusterframestorage{i,:}=clusterframe;
    end


    %movie each cluster occurance

    %specify cluster
    % cluster=24;
    b=cell2mat(clusterframestorage(movie_cluster,1));

    filecount=1;

     for i=1:length(b);

            %create name for count of cluster file
            filename=strcat('cluster',num2str(movie_cluster),'frame',num2str(b(i,1)),'call',num2str(filecount),'.avi')

            % Create a new video with the image sequence
            frame=b(i,1);
            %Construct a VideoWriter object, which creates a Motion-JPEG AVI file by default.
            vidDir=('VideoAnalysis');
            % mkdir('./VideoAnalysis/');
            if ~exist('./VideoAnalysis/', 'dir') %Resolve "Directory already exists" warning
                mkdir('./VideoAnalysis/');
            end

            outputVideo = struct;
            outputVideo = VideoWriter(fullfile(vidDir,filename));
            outputVideo.FrameRate = framerate;
            open(outputVideo);

            %Loop through the image sequence, load each image, and then write it to the video.

            img=[];
            if (frame-ceil(beforeframe*winsize/motionfreq*framerate))<1
                   for ii = 1:(frame+ceil(afterframe*winsize/motionfreq*framerate)) %define frames to write to video
                       img = imread(fullfile(workingDir,imageNames{ii}));
                       writeVideo(outputVideo,img)
                   end
            else
                    for ii = (frame-ceil(beforeframe*winsize/motionfreq*framerate)):(frame+ceil(afterframe*winsize/motionfreq*framerate)) %define frames to write to video
                        
                        if ii <= length(imageNames) % skip if length of ii exceeds imageNames % Zirong 1/26/22
                        img = imread(fullfile(workingDir,imageNames{ii}));   % Index exceeds matrix dimensions.
    %                     imshow(img);
    %                     hold on;
    %                     viscircles([50 50],30,'Color','g');
    %                     hold off;
                        writeVideo(outputVideo,img);
                        end % Zirong 1/26/22
                    end
            end


            close(outputVideo) %Finalize the video file.

            %File may be empty
            videoPath = fullfile(vidDir, filename);
            if isfile(videoPath)
                fileInfo = dir(videoPath);
                if fileInfo.bytes == 0
                    delete(videoPath);
                    warning('Deleted empty video file: %s', videoPath);
                    filecount = filecount-1;
                else

                    %Construct a reader object.
                    stitchedAvi = VideoReader(fullfile(vidDir,filename));
        
                    %Create a MATLAB movie struct from the video frames. Assumes no acc/frame data loss
                    ii = 1
                    while hasFrame(stitchedAvi)
                        mov(ii) = im2frame(readFrame(stitchedAvi));
                        ii = ii+1;
                    end

                end
            end

            %hi=figure
            %imshow(mov(1).cdata, 'Border', 'tight') %Resize the current figure and axes based on the video's width and height, and view the first frame of the movie.

            %movie(mov,2,stitchedAvi.FrameRate)  % plays the movie back 4 times
            %currentframe=(frame-ceil(beforeframe*winsize/motionfreq*framerate)-1);
            %close(hi)


    %         %Save video
    %         mkdir(['./VideoAnalysis/Cluster' num2str(cluster) '/']);
    %         vidDir=(['VideoAnalysis/Cluster' num2str(cluster)]);
    %         outputVideo = struct;
    %         outputVideo = VideoWriter(fullfile(vidDir,['cluster' num2str(cluster) ' mov' num2str(i) ' stitched.avi']));
    %         outputVideo.FrameRate = framerate;
    %         
    %         str = strcat('Fr', num2str(currentframe),'Clust', num2str(AccTrunc34trunc(AccTrunc34trunc(:,2)==currentframe,4)));
    %         title(str);
    %         
    %         subplot of images
    %         figure
    %         currentframe=(frame-ceil(beforeframe*winsize/motionfreq*framerate)-1);
    %         for i=1:sum(~cellfun(@isempty,{mov.cdata}))
    %             subtightplot(ceil((frame+ceil(afterframe*winsize/motionfreq*framerate)-(frame-ceil(beforeframe*winsize/motionfreq*framerate)))/8),8,i,[0.03 0.00001],[],[])
    %             imshow(mov(i).cdata, 'Border', 'tight')
    %             title(str);
    %             currentframe=currentframe+1
    %         end

    filecount=filecount+1;
    end

    % IMPORTANT: where in this code can I make a new folder to save the avi frames to??????
    % mkdir('VideoAnalysis',num2str(movie_cluster));

    % import and make video of frames for specific cluster
    dirData = dir('**/*.avi'); 
    mkdir('VideoAnalysis',num2str(movie_cluster));
    addpath(genpath(pwd));
    test = VideoWriter([pwd ['\VideoAnalysis\' num2str(movie_cluster) '\ClusterMovie.avi']]);
    open(test);
    for i = 1:length(dirData)
        if(contains(dirData(i).name,['cluster' num2str(movie_cluster) 'frame']) && ...
                ~contains(dirData(i).name, "tc"))
            data = importfile(dirData(i).name);
            writeVideo(test, data); 
            %writeVideo(test,eval(erase(dirData(i).name,'.avi')));
            %delete temp videos
            delete(fullfile(pwd, 'VideoAnalysis', strcat(dirData(i).name)))
        end
    end
    close(test);
end

disp('Success! Movies are finished!');
end