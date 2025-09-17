function [OscMessage] = HarpDataFrameToOsc(HarpDataFrame)
%HARPDATAFRAMETOOSC Converts Harp Data Frame to a simple Osc packet

% Create Osc header
% Address equal to "/   " and TypeTage equal to "b"
OscHeader = [47 0 0 0 44 98 0 0 0 0 0];

% Get Harp Data Frame Length
[dummy, frameLength] = size(HarpDataFrame);

% Append
OscMessage = [OscHeader, frameLength, typecast(HarpDataFrame, 'int8')];

% Append a final 0 character
OscMessage = [OscMessage, 0];

end

