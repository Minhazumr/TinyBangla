// TinyBangla Kotlin inference core (+ kotlin-extras), pure Kotlin/JVM.
// No Android, no JSON library, no ML runtime: kotlin-stdlib only.
//
//   gradle compileKotlin compileTestKotlin   # compile core+extras+test
//   gradle contractTest                      # run ContractTest main()
//                                               # (needs weights in
//                                               #  assets/model/, fetched by
//                                               #  ../fetch_weights.sh)
//   gradle check                             # compile + `test` task;
//                                               # ContractTest is a main(),
//                                               # not JUnit, so it is NOT
//                                               # part of `check` (it needs
//                                               # release-asset weights).
//
// No Gradle wrapper is checked in yet: generating one
// (`gradle wrapper --gradle-version 9.3.1`) needs a working Gradle
// daemon, which this VM cannot run (daemon dispatch fails even for an
// empty project); CI installs Gradle 9.3.1 instead. Generate and
// commit the wrapper on the first machine where Gradle runs.
plugins {
    kotlin("jvm") version "2.2.21"
}

repositories {
    mavenCentral()
}

kotlin {
    jvmToolchain(17)
}

sourceSets {
    main {
        kotlin {
            // Core lives here; extras are compiled in the same module,
            // mirroring run_tests.sh (single-module compile, no Android).
            srcDirs("src/main/kotlin", "../kotlin-extras/src/main/kotlin")
        }
    }
    test {
        kotlin {
            srcDirs("src/test/kotlin")
        }
    }
}

tasks.register<JavaExec>("contractTest") {
    group = "verification"
    description = "Runs tinymodel.ContractTestKt against assets/model " +
        "(requires fetched weights: ../fetch_weights.sh)."
    dependsOn(tasks.named("testClasses"))
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set("tinymodel.ContractTestKt")
    args("assets/model")
    doFirst {
        val bin = layout.projectDirectory.file("assets/model/personal_v5.bin").asFile
        check(bin.isFile) {
            "Missing ${bin.path}: weights are release assets, not git-tree " +
                "files. Run ../fetch_weights.sh first."
        }
    }
}
