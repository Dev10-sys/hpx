//  Copyright (c) 2026 Dev10-sys
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Checks the run times the compiler estimates for the functions that the
// algorithms and hpx::post run without a size or a time. The test is built
// with HPX_COMPILER_ANNOTATIONS, and task_sizes_compiler_query.cpp stands for
// the compiler's pass plugin: it estimates every function at 0.5 ns. A body
// without a size then runs a loop as timed_task(body, 0.5 ns) would (see
// task_sizes_timed.cpp), a generic body as well, while a size or a time
// given by the user and the time of the bytes of a builtin operation win
// over the estimate. Built by a compiler that can't load such a plugin, the
// estimates are not queried and the sizes stay unknown.
//
// The test runs on 4 worker threads, with a minimal chunk time of 1 us and
// one chunk per core: a core is given 1000 nano iterations, 2000 of 0.5 ns.

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/modules/timing.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <list>
#include <type_traits>
#include <utility>
#include <vector>

// HPX's headers have to be compiled with HPX_COMPILER_ANNOTATIONS, a
// precompiled header without it would leave nothing to test
#if defined(__clang__) && !defined(_MSC_VER) &&                                \
    !defined(HPX_HAVE_CXX_MODULES) && !defined(HPX_HAVE_COMPILER_ANNOTATIONS)
#error "HPX_COMPILER_ANNOTATIONS did not reach the headers of HPX"
#endif

using namespace std::chrono_literals;
using hpx::chrono::picoseconds;
using hpx::threads::task_size;

namespace {

#if defined(HPX_HAVE_COMPILER_ANNOTATIONS)
    constexpr bool estimated = true;
#else
    constexpr bool estimated = false;
#endif

    // what task_sizes_compiler_query.cpp gives every function, if queried
    constexpr picoseconds estimate = picoseconds(estimated ? 500 : 0);
    constexpr task_size estimated_size =
        estimated ? task_size::nano : task_size::unknown;

    using par = hpx::execution::parallel_policy;

    auto const increment = [](double& d) { d += 1.0; };
    auto const generic_increment = [](auto& d) { d += 1.0; };

    // The sizes the algorithms read for a call of their function
    void test_calls()
    {
        namespace pd = hpx::parallel::detail;

        hpx::threads::task_size_and_time const call =
            pd::task_size_of_call<par, double&>(increment);
        HPX_TEST(call.size == estimated_size);
        HPX_TEST_EQ(call.time.count(), estimate.count());

        // a generic function is estimated for the types the algorithm
        // calls it with
        hpx::threads::task_size_and_time const generic_call =
            pd::task_size_of_call<par, double&>(generic_increment);
        HPX_TEST(generic_call.size == estimated_size);
        HPX_TEST_EQ(generic_call.time.count(), estimate.count());

        // an element passed through a projection has no type to estimate a
        // call with, which must not instantiate the generic function
        hpx::threads::task_size_and_time const projected =
            pd::task_size_of_call<par, pd::unknown_task_size_argument>(
                generic_increment);
        HPX_TEST(projected.size == task_size::unknown);
        HPX_TEST_EQ(projected.time.count(), 0);

        // a size or a time given by the user wins over the estimate
        hpx::threads::task_size_and_time const large =
            pd::task_size_of_call<par, double&>(hpx::large_task(increment));
        HPX_TEST(large.size == task_size::large);
        HPX_TEST_EQ(large.time.count(), 0);

        hpx::threads::task_size_and_time const timed =
            pd::task_size_of_call<par, double&>(
                hpx::timed_task(increment, picoseconds(250)));
        HPX_TEST_EQ(timed.time.count(), 250);

        // a builtin operation keeps the time HPX gives its bytes
        hpx::threads::task_size_and_time const plus =
            pd::task_size_of_call<par, double, double>(std::plus<>());
        HPX_TEST(plus.size == task_size::nano);
        HPX_TEST_EQ(plus.time.count(), 0);
    }

    // The call operators a function without the types of its arguments is
    // asked about with
    void test_call_operators()
    {
        struct lvalue
        {
            int operator()() &
            {
                return 42;
            }
        };
        struct const_lvalue
        {
            int operator()() const&
            {
                return 42;
            }
        };
        struct lvalue_noexcept
        {
            int operator()() & noexcept
            {
                return 42;
            }
        };
        struct const_lvalue_noexcept
        {
            int operator()() const& noexcept
            {
                return 42;
            }
        };

        namespace pd = hpx::parallel::detail;
        HPX_TEST_EQ(pd::task_size_of_call<par>(lvalue()).time.count(),
            estimate.count());
        HPX_TEST_EQ(pd::task_size_of_call<par>(const_lvalue()).time.count(),
            estimate.count());
        HPX_TEST_EQ(pd::task_size_of_call<par>(lvalue_noexcept()).time.count(),
            estimate.count());
        HPX_TEST_EQ(
            pd::task_size_of_call<par>(const_lvalue_noexcept()).time.count(),
            estimate.count());
    }

    // An estimate keeps the rest of what a function gives, such as what each
    // core costs a loop with it
    void test_core_cost_kept()
    {
        std::chrono::nanoseconds const cost(700);
        hpx::threads::task_size_and_time given;
        given.core_cost = cost;

        hpx::threads::task_size_and_time const call =
            hpx::traits::detail::with_compiler_task_time<decltype(increment),
                double&>(given);
        HPX_TEST(call.size == estimated_size);
        HPX_TEST_EQ(call.time.count(), estimate.count());
        HPX_TEST(call.core_cost == cost);
    }

    // The chunker is given a function that runs a whole chunk. The run time of
    // one of its calls is not that of an iteration, so that a loop body
    // without a size keeps an unknown one.
    void test_chunk_function()
    {
        auto const chunk = [](double* first, std::size_t const size) {
            std::fill_n(first, size, 1.0);
        };
        auto const sized = hpx::threads::detail::with_task_size_of(
            [](std::size_t) { return std::size_t(0); }, chunk);
        using sized_type = std::decay_t<decltype(sized)>;

        HPX_TEST(hpx::traits::get_task_size<sized_type>::call(sized) ==
            task_size::unknown);
        HPX_TEST_EQ(
            hpx::traits::get_task_time<sized_type>::call(sized).count(), 0);
    }

    // The size hpx::post stores in the hint of the thread
    void test_hints()
    {
        hpx::threads::thread_schedule_hint hint;
        hpx::threads::detail::set_task_size(hint, [] { return 6 * 7; });
        HPX_TEST(hint.task_size() == estimated_size);

        // a size given by the user wins
        hpx::threads::detail::set_task_size(
            hint, hpx::large_task([] { return 6 * 7; }));
        HPX_TEST(hint.task_size() == task_size::large);

        // so does a time or the bytes of a function without a size
        hpx::threads::task_size_and_time timing;
        timing.time = picoseconds(250);
        hpx::threads::detail::set_task_size(hint,
            hpx::threads::detail::with_task_size([] { return 6 * 7; }, timing));
        HPX_TEST(hint.task_size() == task_size::unknown);

        timing.time = picoseconds(0);
        timing.bytes = 16;
        hpx::threads::detail::set_task_size(hint,
            hpx::threads::detail::with_task_size([] { return 6 * 7; }, timing));
        HPX_TEST(hint.task_size() == task_size::unknown);

        // without arguments, a generic function has no call operator to
        // estimate, which must not be instantiated either
        hpx::threads::detail::set_task_size(hint, [](auto&&... ts) {
            static_assert(sizeof...(ts) != 0, "not called without arguments");
        });
        HPX_TEST(hint.task_size() == task_size::unknown);
    }

    // A generic body that compiles only for the lvalue that for_loop calls it
    // with for a forward iterator
    void test_loop_variable()
    {
        std::list<double> v(100, 0.0);
        auto const increment_element = [](std::list<double>::iterator& it) {
            *it += 1.0;
        };
        hpx::experimental::for_loop(
            hpx::execution::par, v.begin(), v.end(), [&](auto&& it) {
                increment_element(std::forward<decltype(it)>(it));
            });
        hpx::experimental::for_loop(hpx::execution::par(hpx::execution::task),
            v.begin(), v.end(),
            [&](auto&& it) {
                increment_element(std::forward<decltype(it)>(it));
            })
            .get();
        HPX_TEST(
            std::all_of(v.begin(), v.end(), [](double d) { return d == 2.0; }));
    }

    struct element
    {
        int& get()
        {
            return value;
        }

        int value = 1;
    };

    // The compiler is asked about the calls the algorithms make: these generic
    // functions compile only if their arguments are const as in the loops
    void test_argument_types()
    {
        // the result so far is a variable of the loop, the elements are const
        std::vector<int> ones(1000, 1);
        auto const add = [](auto& sum, auto& i) {
            static_assert(
                std::is_const_v<std::remove_reference_t<decltype(i)>>);
            return sum += i;
        };
        HPX_TEST_EQ(
            hpx::reduce(hpx::execution::par, ones.begin(), ones.end(), 0, add),
            1000);

        // these compare copies of the elements
        std::vector<element> const v(1000);
        auto const less = [](auto&& a, auto&& b) { return a.get() < b.get(); };
        HPX_TEST(hpx::min_element(hpx::execution::par, v.begin(), v.end(),
                     less) == v.begin());
        HPX_TEST(hpx::max_element(hpx::execution::par, v.begin(), v.end(),
                     less) == v.begin());
        auto const minmax =
            hpx::minmax_element(hpx::execution::par, v.begin(), v.end(), less);
        HPX_TEST(minmax.min == v.begin());
        HPX_TEST(minmax.max == v.end() - 1);

        std::vector<element> kept(v.size());
        HPX_TEST(hpx::unique_copy(hpx::execution::par, v.begin(), v.end(),
                     kept.begin(), [](auto&& last, auto&& next) {
                         return last.get() == next.value;
                     }) == kept.begin() + 1);

        std::vector<element> w(1000);
        HPX_TEST(hpx::find_first_of(hpx::execution::par, v.begin(), v.end(),
                     w.begin(), w.begin() + 2, [](auto&& a, auto&& b) {
                         return a.get() == b.get();
                     }) == v.begin());

        // the quicksort compares the elements in place
        w.back().value = 0;
        hpx::ranges::sort(hpx::execution::par, w, std::less<>(),
            [](element& e) { return e.value; });
        HPX_TEST_EQ(w.front().value, 0);
    }

#if defined(HPX_HAVE_DATAPAR)
    // The vectorizing policies call the function with vector packs, and with
    // the elements that don't fill one: the compiler isn't asked for them
    template <typename ExPolicy>
    void test_vectorizing_policy(ExPolicy const& policy)
    {
        namespace pd = hpx::parallel::detail;

        hpx::threads::task_size_and_time const call =
            pd::task_size_of_call<ExPolicy, double&>(generic_increment);
        HPX_TEST(call.size == task_size::unknown);
        HPX_TEST_EQ(call.time.count(), 0);

        // the size given by the user is still used
        hpx::threads::task_size_and_time const nano =
            pd::task_size_of_call<ExPolicy, double&>(
                hpx::nano_task(generic_increment));
        HPX_TEST(nano.size == task_size::nano);

        // not a multiple of the size of a pack
        std::vector<double> v(1001, 1.0), w(1001, 0.0);

        hpx::for_each(policy, v.begin(), v.end(), generic_increment);
        hpx::for_each_n(policy, v.begin(), v.size(), generic_increment);
        hpx::experimental::for_loop(policy, 0, 1001, [&](auto i) {
            for (std::size_t e = 0; e != hpx::parallel::traits::size(i); ++e)
                v[hpx::parallel::traits::get(i, e)] += 1.0;
        });
        hpx::transform(policy, v.begin(), v.end(), w.begin(),
            [](auto& d) { return d + 1.0; });
        hpx::transform(policy, v.begin(), v.end(), w.begin(), w.begin(),
            [](auto& d, auto& e) { return d + e; });
        HPX_TEST(
            std::all_of(w.begin(), w.end(), [](double d) { return d == 9.0; }));
        HPX_TEST_EQ(hpx::count_if(policy, w.begin(), w.end(),
                        [](auto const& d) { return d == 9.0; }),
            static_cast<std::ptrdiff_t>(w.size()));
    }
#endif

    struct recorded
    {
        std::size_t cores = 0;
        std::size_t chunk_size = 0;
    };

    struct recording_parameters
      : hpx::execution::experimental::task_size_chunk_size
    {
        explicit recording_parameters(recorded* out) noexcept
          : task_size_chunk_size(1us, 1)
          , out_(out)
        {
        }

        template <typename Executor>
        void collect_execution_parameters(Executor&&, std::size_t,
            std::size_t const cores, std::size_t,
            std::size_t const chunk_size) const noexcept
        {
            out_->cores = cores;
            out_->chunk_size = chunk_size;
        }

        recorded* out_;
    };

    // A loop body whose size is given for the type of its argument
    struct sized_by_argument
    {
        void operator()(std::size_t const i) const
        {
            v[i] += 1.0;
        }

        std::vector<double>& v;
    };
}    // namespace

template <>
struct hpx::execution::experimental::is_executor_parameters<
    recording_parameters> : std::true_type
{
};

template <typename Arg>
    requires(std::is_same_v<std::remove_cvref_t<Arg>, std::size_t>)
struct hpx::traits::get_task_size_for<sized_by_argument, Arg>
{
    static constexpr task_size value = task_size::nano;

    [[nodiscard]] static constexpr task_size call(
        sized_by_argument const&) noexcept
    {
        return value;
    }
};

namespace {

    constexpr std::size_t count = 4000;

    // The split of the loop for the given cores (on 4 workers) and the
    // minimal iterations of a chunk (1 us of them), on the workers this run
    // has: a CI runner may give the test fewer than 4.
    template <typename Run>
    void check_split(
        Run&& run, std::size_t const cores, std::size_t const min_iterations)
    {
        // par on the parallel executor, whose chunking the checks describe
        // (see task_sizes_timed.cpp)
        recorded result;
        auto policy =
            hpx::execution::par.on(hpx::execution::parallel_executor())
                .with(recording_parameters(&result));
        run(policy);

        std::size_t const available = (std::max) (std::size_t(1),
            hpx::execution::experimental::processing_units_count(
                hpx::execution::parallel_executor()));
        std::size_t const expected_cores = (std::min) (cores, available);
        std::size_t const expected_chunk = expected_cores <= 1 ?
            count :
            (std::max) ((count + expected_cores - 1) / expected_cores,
                min_iterations);

        HPX_TEST_EQ(result.cores, expected_cores);
        HPX_TEST_EQ(result.chunk_size, expected_chunk);
    }

    // The chunks of loops whose bodies have no size: 0.5 ns, two cores of
    // 2000 iterations. Without the estimates it isn't called.
    [[maybe_unused]] void test_loops()
    {
        std::vector<double> v(count, 0.0);

        check_split(
            [&](auto& policy) {
                hpx::for_each(policy, v.begin(), v.end(), increment);
            },
            2, 2000);
        check_split(
            [&](auto& policy) {
                hpx::for_each(policy, v.begin(), v.end(), generic_increment);
            },
            2, 2000);
        check_split(
            [&](auto& policy) {
                hpx::transform(policy, v.begin(), v.end(), v.begin(),
                    [](double d) { return d + 1.0; });
            },
            2, 2000);
        check_split(
            [&](auto& policy) {
                hpx::experimental::for_loop(policy, std::size_t(0), v.size(),
                    [&v](std::size_t i) { v[i] += 1.0; });
            },
            2, 2000);
        HPX_TEST(
            std::all_of(v.begin(), v.end(), [](double d) { return d == 4.0; }));

        // the user's size and time win: a nano body takes 4 cores of 1000,
        // one of 0.25 ns a single core
        check_split(
            [&](auto& policy) {
                hpx::for_each(
                    policy, v.begin(), v.end(), hpx::nano_task(increment));
            },
            4, 1000);
        check_split(
            [&](auto& policy) {
                hpx::for_each(policy, v.begin(), v.end(),
                    hpx::timed_task(increment, picoseconds(250)));
            },
            1, count);

        // so does a size given for the type of the loop variable
        check_split(
            [&](auto& policy) {
                hpx::experimental::for_loop(
                    policy, std::size_t(0), v.size(), sized_by_argument{v});
            },
            4, 1000);

        // a builtin operation keeps the time of its bytes: adding two doubles
        // into a third moves 24 bytes, 0.75 ns at 16 bytes per ns, three
        // cores of 1334 iterations
        std::vector<double> a(count, 1.0), b(count, 2.0), c(count, 0.0);
        check_split(
            [&](auto& policy) {
                hpx::transform(policy, a.begin(), a.end(), b.begin(), c.begin(),
                    std::plus<>());
            },
            3, 1334);
        HPX_TEST_EQ(c[count - 1], 3.0);
    }

    int hpx_main(int, char**)
    {
        // the time of the bytes of builtin operations at copy_bytes_per_ns
        // for every footprint, whatever the caches (see task_sizes_timed.cpp)
        hpx::execution::experimental::detail::set_memory_rates({});

        test_calls();
        test_call_operators();
        test_core_cost_kept();
        test_chunk_function();
        test_hints();
        test_loop_variable();
        test_argument_types();
#if defined(HPX_HAVE_DATAPAR)
        test_vectorizing_policy(hpx::execution::simd);
        test_vectorizing_policy(hpx::execution::par_simd);
#endif
        if constexpr (estimated)
        {
            test_loops();
        }
        return hpx::local::finalize();
    }
}    // namespace

int main(int argc, char* argv[])
{
    // an entry of the parallel executor replaces its default costs, whose
    // start cost would run these short loops on one core (see
    // task_sizes_timed.cpp)
    hpx::local::init_params params;
    params.cfg = {"hpx.task_size_chunk_size.parallel.min_chunk_time_us!=1"};
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv, params), 0);
    return hpx::util::report_errors();
}
