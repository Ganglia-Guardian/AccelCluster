function [message, sourceHost] = ReceiveRxDatagram(socket, rxPacket)
%RECEIVERXDATAGRAM Waits for a Datagram and return it.

socket.receive(rxPacket);

message = rxPacket.getData;
message = message(1:rxPacket.getLength);
message = transpose(message);

inetAddress = rxPacket.getAddress;
sourceHost = char(inetAddress.getHostAddress);

end

