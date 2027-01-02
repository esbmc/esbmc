// SPDX-License-Identifier: MIT
// #12871: checked arithmetic reverts on overflow, so no wrapped value is seen.
pragma solidity ^0.8.0;
contract C {
    function add(uint8 a) public pure { uint8 b = a + 1; assert(b > a); }
    function add256(uint a) public pure { uint b = a + 1; assert(b > a); }
    function sub(uint a, uint b) public pure { uint c = a - b; assert(c <= a); }
    function mul(uint8 a) public pure { uint8 b = a * 2; assert(b >= a); }
    function neg(int8 a) public pure { int8 b = -a; assert(b != -128); }
    function div(int8 a) public pure { int8 b = a / -1; assert(b != -128); }
    function addassign(uint8 a) public pure { uint8 b = a; b += 1; assert(b > a); }
    function subassign(int8 a) public pure { int8 b = a; b -= 1; assert(b < a); }
    function inc(uint8 a) public pure { uint8 b = a; b++; assert(b > a); }
    function dec(uint a) public pure { uint b = a; --b; assert(b < a); }
    function nested(uint8 a) public pure { assert(a + 1 != 0); }
    function short_circuit(uint8 a) public pure { assert(a == 0 || a - 1 < 255); }
}
