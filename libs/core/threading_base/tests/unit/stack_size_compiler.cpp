//  Copyright (c) 2026 Dev10-sys
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Checks the stack sizes of functions the compiler proved never to suspend.
// The test is built with HPX_COMPILER_ANNOTATIONS, and
// stack_size_compiler_query.cpp stands for the compiler's pass plugin: it
// proves of every function that it never suspends. set_stack_size then gives
// a function without a stack size of its own no stack, where the default
// stack would be used, while a stack size of the function and a larger stack
// asked for by the caller win. Built by a compiler that can't load such a
// plugin, nothing is proven and the stack sizes stay as they are.
//
// A thread created with the stack size set_stack_size gives runs the
// function, as it will once HPX reads the stack size of a function where it
// reads its task size today.

#include <hpx/execution.hpp>
#include <hpx/functional.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/thread.hpp>

#include <atomic>

using hpx::threads::thread_stacksize;

namespace {

#if defined(HPX_HAVE_COMPILER_ANNOTATIONS)
    constexpr bool proven = true;
#else
    constexpr bool proven = false;
#endif

    constexpr thread_stacksize proven_or(thread_stacksize const given)
    {
        return proven ? thread_stacksize::nostack : given;
    }

    thread_stacksize stack_size_for(
        thread_stacksize stack_size, auto const& f) noexcept
    {
        hpx::threads::detail::set_stack_size(stack_size, f);
        return stack_size;
    }

    void test_default_stacks()
    {
        auto const f = [] { return 6 * 7; };

        // the default stack, given or not yet known, isn't needed
        HPX_TEST(stack_size_for(thread_stacksize::default_, f) ==
            proven_or(thread_stacksize::default_));
        HPX_TEST(stack_size_for(thread_stacksize::unknown, f) ==
            proven_or(thread_stacksize::unknown));

        // a function with parameters, asked about with them
        auto const g = [](int i, double d) { return i * d; };
        HPX_TEST(stack_size_for(thread_stacksize::default_, g) ==
            proven_or(thread_stacksize::default_));
    }

    void test_larger_stacks_are_kept()
    {
        auto const f = [] { return 6 * 7; };

        // a larger stack is asked for on purpose, for deep recursion, and
        // the stack of the creating thread is a choice of the caller
        HPX_TEST(stack_size_for(thread_stacksize::medium, f) ==
            thread_stacksize::medium);
        HPX_TEST(stack_size_for(thread_stacksize::huge, f) ==
            thread_stacksize::huge);
        HPX_TEST(stack_size_for(thread_stacksize::current, f) ==
            thread_stacksize::current);
    }

    void test_stack_sizes_of_the_user_win()
    {
        auto const f = [] { return 6 * 7; };

        HPX_TEST(stack_size_for(thread_stacksize::default_,
                     hpx::threads::large_stack(f)) == thread_stacksize::large);
        HPX_TEST(stack_size_for(thread_stacksize::default_,
                     hpx::threads::no_stack(f)) == thread_stacksize::nostack);

        // a task size is no stack size, and the call operator of the wrapper
        // is a template, which isn't asked about without arguments
        HPX_TEST(stack_size_for(thread_stacksize::default_,
                     hpx::threads::nano_task(f)) == thread_stacksize::default_);
    }

    void test_deferred_calls()
    {
        // hpx::async binds the arguments of the function in a deferred
        // call, whose call operator takes none
        auto const g = [](int i) { return 6 * i; };
        HPX_TEST(stack_size_for(thread_stacksize::default_,
                     hpx::util::deferred_call(g, 7)) ==
            proven_or(thread_stacksize::default_));
    }

    void test_threads()
    {
        std::atomic<int> result(0);
        auto const f = [&result] {
            result.store(42, std::memory_order_release);
        };
        thread_stacksize const stack_size =
            stack_size_for(thread_stacksize::default_, f);
        HPX_TEST(stack_size == proven_or(thread_stacksize::default_));

        hpx::post(hpx::execution::experimental::with_stacksize(
                      hpx::execution::parallel_executor(), stack_size),
            f);
        while (result.load(std::memory_order_acquire) != 42)
        {
            hpx::this_thread::yield();
        }
        HPX_TEST_EQ(result.load(), 42);
    }

    void test_generic_functions()
    {
        // without arguments, a generic function has no call operator to ask
        // about, which must not be instantiated either
        auto const generic = [](auto&&... ts) {
            static_assert(sizeof...(ts) != 0, "not called without arguments");
        };
        HPX_TEST(stack_size_for(thread_stacksize::default_, generic) ==
            thread_stacksize::default_);
    }

    int hpx_main()
    {
        test_default_stacks();
        test_larger_stacks_are_kept();
        test_stack_sizes_of_the_user_win();
        test_deferred_calls();
        test_threads();
        test_generic_functions();
        return hpx::local::finalize();
    }
}    // namespace

int main(int argc, char* argv[])
{
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv), 0);
    return hpx::util::report_errors();
}
