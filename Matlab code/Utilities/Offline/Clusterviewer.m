% Create a temporary working folder to store the image sequence in the experiment folder.
%workingDir = ('./aviimages');
%if ~exist((workingDir))
%    mkdir(workingDir);
%end

%vidDir = ('./VideoAnalysis/35');
%if ~exist((vidDir))
%    mkdir(vidDir);
%end

%% Setup - Create a temporary working folder to store the image sequence.
workingDir = ('./VideoAnalysis/35');
mkdir(workingDir)
mkdir(workingDir,'clustervideo')

%% Create VideoReader - Create a VideoReader to use for reading frames from the file.
shuttleVideo = VideoReader('shuttle.avi');

%% Create the Image Sequence - Loop through the video, reading each frame into a width-by-height-by-3 array named img. 
% Write out each image to a JPEG file with a name in the form imgN.jpg, where N is the frame number.
ii = 1;
while hasFrame(shuttleVideo)
   img = readFrame(shuttleVideo);
   filename = [sprintf('%03d',ii) '.jpg'];
   fullname = fullfile(workingDir,'images',filename);
   imwrite(img,fullname)    % Write out to a JPEG file (img1.jpg, img2.jpg, etc.)
   ii = ii+1;
end

%% Find Image File Names -  Find all the JPEG file names in the images folder. Convert the set of image names to a cell array.
imageNames = dir(fullfile(workingDir,'images','*.jpg'));
imageNames = {imageNames.name}';

%% Create New Video with the Image Sequence - Construct a VideoWriter object, which creates a Motion-JPEG AVI file by default.
outputVideo = VideoWriter(fullfile(workingDir,'shuttle_out.avi'));
outputVideo.FrameRate = shuttleVideo.FrameRate;
open(outputVideo)

% Loop through the image sequence, load each image, and then write it to the video.
for ii = 1:length(imageNames)
   img = imread(fullfile(workingDir,'images',imageNames{ii}));
   writeVideo(outputVideo,img)
end

% Finalize the video file.
close(outputVideo)

%% View the Final Video. 
%Construct a reader object.
shuttleAvi = VideoReader(fullfile(workingDir,'shuttle_out.avi'));

%% Create a MATLAB movie struct from the video frames.
ii = 1;
while hasFrame(shuttleAvi)
   mov(ii) = im2frame(readFrame(shuttleAvi));
   ii = ii+1;
end

% Resize the current figure and axes based on the video's width and height, and view the first frame of the movie.
figure 
imshow(mov(1).cdata, 'Border', 'tight')

% Play back the movie once at the video's frame rate.
movie(mov,1,shuttleAvi.FrameRate)

