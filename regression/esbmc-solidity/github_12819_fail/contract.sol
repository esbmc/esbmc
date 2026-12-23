// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract A {}

contract C {
    function test() public view {
        uint n = msg.data.length;
        uint m = address(this).code.length + type(A).creationCode.length;
        assert(m >= 0);
        assert(n < 1000);
    }
}
