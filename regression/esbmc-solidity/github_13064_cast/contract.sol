// SPDX-License-Identifier: MIT
pragma solidity >=0.8.0;

contract Receiver {
    function onReceived() external pure returns (uint) { return 3; }
}
contract Vault {
    function withdraw(address to) external {
        assert(Receiver(msg.sender).onReceived() == 3);
        assert(Receiver(to).onReceived() == 3);
    }
}
