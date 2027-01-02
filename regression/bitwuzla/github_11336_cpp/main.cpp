// Issue #11336: operator== on a quantified struct variable crashed Bitwuzla.
struct pos_t
{
  int x;
  int y;
};
bool operator==(const pos_t &lhs, const pos_t &rhs)
{
  return lhs.x == rhs.x && lhs.y == rhs.y;
}
int main()
{
  pos_t b_pos;
  pos_t c_pos;
  __ESBMC_assert(__ESBMC_forall(&c_pos, c_pos == b_pos), "eq yes quant");
}
