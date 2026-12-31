// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

library L {
    function at(bytes memory a, uint i) internal pure returns (bytes1) {
        return a[i];
    }
    function size(string memory s) internal pure returns (uint) {
        return bytes(s).length;
    }
}

contract C {
    function test() public pure {
        bytes memory b = new bytes(2);
        b[1] = 0x42;
        assert(L.at(new bytes(2), 0) == 0);
        assert(L.size("abc") == 3);
        assert(L.at(b, 1) == 0x42);
    }
}
