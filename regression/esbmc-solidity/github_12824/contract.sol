abstract contract I { function a() internal virtual returns (uint256); }

contract C is I {
    function a() internal override returns (uint256) { return 42; }

    function test() public { assert(a() == 42); }
}
