// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    bytes array;

    function test() public {
        delete array;
        array.push() = 0x01;
        array.push() = 0x02;
        assert(array.length == 2);
        assert(array[1] == 0x01);
    }
}
