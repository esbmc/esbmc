#include <util/lang/typecheck.h>
#include <util/message/message.h>
#include <exception>

bool typecheckt::typecheck_main()
{
  try
  {
    typecheck();
  }

  catch (const std::exception &e)
  {
    log_error("{}", e.what());
    abort();
  }

  return false;
}
