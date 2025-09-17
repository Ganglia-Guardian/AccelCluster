function [FrameIsTheExpected] = FilterHarpDataFrame(HarpDataFrame, AddressRegister, Operation)
% FILTERDATAFRAME Checks if the Harp Data Frame is the expected.
%
%   FilterHarpDataFrame(HarpDataFrame, AddressRegister, Operation)
%
%	If AddressRegister is negative, the comparison is ignored
%   Operation = 'Read', 'Write', 'Event', 'Any'

FrameIsTheExpected = true;

if HarpDataFrame(1,3) ~= AddressRegister
    FrameIsTheExpected = false;
    return
end

if AddressRegister < 0
	FrameIsTheExpected = true;
end

switch Operation
    case 'Read'
        if HarpDataFrame(1,1) ~= 1 && HarpDataFrame(1,1) ~= 9
            FrameIsTheExpected = false;
            return
        end
           
    case 'Write'
        if HarpDataFrame(1,1) ~= 2 && HarpDataFrame(1,1) ~= 10
            FrameIsTheExpected = false;
            return
        end
        
    case 'Event'
        if HarpDataFrame(1,1) ~= 3
            FrameIsTheExpected = false;
            return
        end
        
    otherwise
            return
end