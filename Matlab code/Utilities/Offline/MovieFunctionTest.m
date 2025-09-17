addpath(genpath('D:\Ananya\Functions_for_ZAPipeline')); %have to change if path changes
addpath(genpath(fileparts(pwd)));
dirData = dir('**/*.avi'); %loads all .mat files from previous pipeline

% old code
% % don't need following3 sections of code if the for loop since the next
% % section seems to work
% for i = 1:length(dirData)
%     importfile(dirData(i).name);
% end
% 
% no_avi_str1 = erase(dirData(1).name,'.avi');
% moviestruct = eval(no_avi_str1); 
% for i = 2:length(dirData)
%     no_avi_str = erase(dirData(i).name,'.avi');
%     moviestruct = [moviestruct,eval(no_avi_str)];
% end
% 
% % no longer need movie function
% % saves avi file to specific cluster folder
% v = VideoWriter([pwd ['\VideoAnalysis\' num2str(numcluster) '\ClusterMovie.avi']]);
% open(v);
% writeVideo(v,moviestruct);
% close(v);
%% For the new goals

% first step: load library into movie folder, determine number of clusters
% do this step every iteration of the for loop
dirLibrarySearch = dir('**/*.mat'); %have to be in cluster folder for this to work
for libcounter = 1:length(dirLibrarySearch)
    if strcmp(dirLibrarySearch(libcounter).name,'session_1_out.mat') == 1
        load(dirLibrarySearch(libcounter).name)
    end
end
clusteramt = length(Library.clusters);

% create folder in VideoAnalysis for each cluster for the frames and movie
i = 7; %example
mkdir('VideoAnalysis',num2str(i));

% import and make video of frames for specific cluster
test = VideoWriter([pwd ['\VideoAnalysis\' num2str(numcluster) '\ClusterMovie.avi']]);
open(test);
for i = 1:length(dirData)
    if(contains(dirData(i).name,['cluster' num2str(numcluster) 'frame']))
        importfile(dirData(i).name);
        writeVideo(test,eval(erase(dirData(i).name,'.avi')));
    end
end
close(test);

% for i = 1:length(dirData)
%     if(contains(dirData(i).name,['cluster' num2str(numcluster) 'frame']))
%         if exist newDirData var
%             newDirData = dirData(i);
%         else
%             newDirData = [newDirData,dirData(i)];
%         end
%     end
% end

% newDirData = dirData(1);
% newDirData = [newDirData dirData(2)]


% old code with movie function
% figure(1);
% title(['Cluster ' num2str(numcluster)]);
% movie(gcf,moviestruct);
% savefig('Test');
% saveas(figure(1),[pwd '/subFolderName/myFig.fig']); %hardcoded, how do I automate
% saveas(figure(1),[pwd ['\VideoAnalysis\' num2str(numcluster) '\ClusterMovie.fig']]); %is NOT saving movie