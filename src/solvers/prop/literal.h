#ifndef CPROVER_PROPDEC_LITERAL_H
#define CPROVER_PROPDEC_LITERAL_H

#include <cstdint>
#include <vector>

class literalt
{
public:
  // constructors
  literalt() = default;

  literalt(unsigned v, bool sign)
  {
    set(v, sign);
  }

  class literalt negation() const
  {
    literalt result(*this);
    result.invert();
    return result;
  }

  friend bool operator==(const literalt a, const literalt b)
  {
    return a.l == b.l;
  }

  friend bool operator!=(const literalt a, const literalt b)
  {
    return a.l != b.l;
  }

  // for sets
  friend bool operator<(const literalt a, const literalt b)
  {
    return a.l < b.l;
  }

  unsigned var_no() const
  {
    return l >> 1;
  }

  bool sign() const
  {
    return l & 1;
  }

  void set(unsigned _l)
  {
    l = _l;
  }

  void set(unsigned v, bool sign)
  {
    l = (v << 1) | ((unsigned)sign);
  }

  unsigned get() const
  {
    return l;
  }

  void invert()
  {
    l ^= 1;
  }

  void clear()
  {
    l = 0;
  }

  void swap(literalt &x)
  {
    std::swap(x.l, l);
  }

  // constants
  void make_true()
  {
    set(const_var_no(), true);
  }

  void make_false()
  {
    set(const_var_no(), false);
  }

  bool is_true() const
  {
    return is_constant() && sign();
  }

  bool is_false() const
  {
    return is_constant() && !sign();
  }

  friend literalt const_literal(bool value)
  {
    literalt l;
    l.set(literalt::const_var_no(), value);
    return l;
  }

  bool is_constant() const
  {
    return var_no() == const_var_no();
  }

  friend literalt neg(literalt a)
  {
    return a.negation();
  }
  friend literalt pos(literalt a)
  {
    return a;
  }

  static unsigned const_var_no()
  {
    return (unsigned(-1) << 1) >> 1;
  }

protected:
  uint64_t l;
};

// constants
literalt const_literal(bool value);

literalt neg(literalt a);
literalt pos(literalt a);

typedef std::vector<literalt> bvt;

#endif
