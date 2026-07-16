% function [clusterframestorage]=MovClustSaveJT(imageNames, AccTrunc34trunc, Library, cluster, framerate, repeats,winsize, framerateori)
addpath(genpath('C:\Users\Ziron\Desktop\Matlab\Closed_loop\Utilities\Offline'))
addpath(genpath('C:\Users\Ziron\Desktop\Matlab\Closed_loop\Utilities\Online'))
addpath(genpath('C:\Users\Ziron\Desktop\Matlab\Closed_loop\Utilities\Offline\Clustering Utilities'))
addpath(genpath('D:\Ananya\Functions_for_ZAPipeline')); %have to change if path changes
addpath(genpath(fileparts(pwd)));
load("pairedextractedacced.mat");
load("Library.mat");
load("DataOutput.mat");
% loads .mat files into the workspace
dirLibrarySearch = dir('**/*.mat'); %have to be in cluster folder for this to work
for libcounter = 16:length(dirLibrarySearch)
    load(dirLibrarySearch(libcounter).name);
%     if strcmp(dirLibrarySearch(libcounter).name,'session_1_out.mat') == 1
%         load(dirLibrarySearch(libcounter).name)
%     end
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
    framerate= 30; %30 frames per sec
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
            frame=b(i,1)
            %Construct a VideoWriter object, which creates a Motion-JPEG AVI file by default.
            vidDir=('VideoAnalysis');
            mkdir('./VideoAnalysis/');

            outputVideo = struct;
            outputVideo = VideoWriter(fullfile(vidDir,filename));
            outputVideo.FrameRate = framerate;
            open(outputVideo);

            %Loop through the image sequence, load each image, and then write it to the video.

            img=[]
            if (frame-ceil(beforeframe*winsize/motionfreq*framerate))<1
                   for ii = 1:(frame+ceil(afterframe*winsize/motionfreq*framerate)) %define frames to write to video
                        img = imread(fullfile(workingDir,imageNames{ii}));
                        writeVideo(outputVideo,img)
                   end
            else
                    for ii = (frame-ceil(beforeframe*winsize/motionfreq*framerate)):(frame+ceil(afterframe*winsize/motionfreq*framerate)) %define frames to write to video
                        img = imread(fullfile(workingDir,imageNames{ii}));
    %                     imshow(img);
    %                     hold on;
    %                     viscircles([50 50],30,'Color','g');
    %                     hold off;
                        writeVideo(outputVideo,img);
                    end
            end


            close(outputVideo) %Finalize the video file.

            %Construct a reader object.

            stitchedAvi = VideoReader(fullfile(vidDir,filename));

            %Create a MATLAB movie struct from the video frames. Assumes no acc/frame data loss
            ii = 1
            while hasFrame(stitchedAvi)
                mov(ii) = im2frame(readFrame(stitchedAvi));
                ii = ii+1;
            end

            hi=figure
            imshow(mov(1).cdata, 'Border', 'tight') %Resize the current figure and axes based on the video's width and height, and view the first frame of the movie.

            movie(mov,2,stitchedAvi.FrameRate)  % plays the movie back 4 times
            currentframe=(frame-ceil(beforeframe*winsize/motionfreq*framerate)-1)
            close(hi)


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
        if(contains(dirData(i).name,['cluster' num2str(movie_cluster) 'frame']))
            importfile(dirData(i).name);
            writeVideo(test,eval(erase(dirData(i).name,'.avi')));
        end
    end
    close(test);
end