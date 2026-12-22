// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

struct S { uint x; }

function get(S memory s) pure returns (uint) { return s.x; }
function add(S memory s, uint n) pure returns (uint) { return s.x + n; }

using { get, add } for S;

contract C {
    function test() public pure {
        S memory s = S(3);
        assert(s.get() == 3);
        assert(s.add(4) == 4);
    }
}
