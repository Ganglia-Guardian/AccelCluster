function [Error, FrameIsCorrupted] = CheckHarpDataFrame(HarpDataFrame)
% CHECKHARPDATAFRAME Check if the Harp Data Frame is uncorrupted.
%
%   CheckHarpDataFrame(HarpDataFrame)
%

Error = false;
FrameIsCorrupted = false;

%% Check checkum, header and type
[dummy, frame_length] = size(HarpDataFrame);
checksum = rem(sum(uint32(HarpDataFrame)),256) - HarpDataFrame(1,frame_length);

if checksum ~= HarpDataFrame(1,frame_length)
    FrameIsCorrupted = true;
    return
end

header = HarpDataFrame(1,1);

if header ~= 1 && header ~= 2 && header ~= 3 && header ~= 9 && header ~= 10   
    FrameIsCorrupted = true;
    return
end

size_of_type = bitand(HarpDataFrame(1,5), 15);

if size_of_type ~= 1 && size_of_type ~= 2 && size_of_type ~= 4 && size_of_type ~= 8
    FrameIsCorrupted = true;
    return
end

size_of_array = (frame_length - 10) / size_of_type;

if rem(size_of_array,1) > 0
    FrameIsCorrupted = true;
    return
end

%% Check if an error was reported
if header == 9 || header == 10
    Error = true;
end

%% Create Output array
type = HarpDataFrame(1,5);

switch type
    case 1 % U8
    case 129 % S8
    
    case 2 % U16
    case 130 % S16
    
    case 4 % U32
    case 132 % S32
    
    case 8 % U64
    case 136 % S64
        
    case 68 % Float
        
    case 1 + 16 % U8
    case 129 + 16 % S8
    
    case 2 + 16 % U16
    case 130 + 16 % S16
    
    case 4 + 16 % U32
    case 132 + 16 % S32
    
    case 8 + 16 % U64
    case 136 + 16 % S64
        
    case 68 + 16 % Float
        
    otherwise   
        FrameIsCorrupted = true;
        return
end
